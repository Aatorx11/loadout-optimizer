"""Exact three-slot search. Memory scales with the chunk and retained frontier."""
import math
import time
import numpy as np
from rules import METRICS, RAW_KEYS, evaluate, finite

CHUNK_SIZE = 32768
MAX_COMBINATIONS = 200_000_000
QUERY_KEYS = {'character_id', 'mode', 'objectives', 'bounds', 'fixed', 'exclude', 'scope',
              'rarities', 'min_level', 'max_level', 'name', 'require_stats', 'exclude_locked',
              'top_k', 'item_bounds'}


def validate_query(q):
    if not isinstance(q, dict):
        raise ValueError('Expected a query object')
    extra = set(q) - QUERY_KEYS
    if extra:
        raise ValueError('Unknown query fields: ' + ', '.join(sorted(extra)))
    q = dict(q)
    q.setdefault('mode', 'lexicographic')
    q.setdefault('scope', 'available')
    q.setdefault('objectives', [{'key': 'Power'}, {'key': 'Focus'}, {'key': 'Speed'}])
    q.setdefault('top_k', 30)
    if q['mode'] not in ('lexicographic', 'weighted', 'pareto') or q['scope'] not in ('available', 'all', 'unequipped'):
        raise ValueError('Unknown ranking mode or ownership scope')
    if type(q['top_k']) is not int or not 1 <= q['top_k'] <= 500:
        raise ValueError('top_k must be an integer from 1 to 500')
    objectives = q['objectives']
    if not isinstance(objectives, list) or not 1 <= len(objectives) <= 8:
        raise ValueError('Specify between one and eight objectives')
    if q['mode'] == 'pareto' and len(objectives) > 3:
        raise ValueError('Pareto ranking supports up to three objectives')
    keys = []
    for obj in objectives:
        if not isinstance(obj, dict) or set(obj) - {'key', 'direction', 'weight'}:
            raise ValueError('Each objective accepts only key, direction and weight')
        key = obj.get('key')
        if key not in METRICS or key in keys:
            raise ValueError(f'Unknown or repeated objective: {key}')
        keys.append(key)
        if obj.get('direction', 'max') not in ('max', 'min') or finite(obj.get('weight', 1)) <= 0:
            raise ValueError('Use max or min and a positive weight')
    for field in ('bounds', 'item_bounds'):
        value = q.get(field, {})
        if not isinstance(value, dict):
            raise ValueError('Expected a mapping of attribute bounds')
        for key, limits in value.items():
            allowed = RAW_KEYS if field == 'item_bounds' else METRICS
            if key not in allowed or not isinstance(limits, dict) or not limits or set(limits) - {'min', 'max'}:
                raise ValueError(f'Invalid bounds for {key}')
            low = finite(limits['min']) if 'min' in limits else -math.inf
            high = finite(limits['max']) if 'max' in limits else math.inf
            if low > high:
                raise ValueError(f'Lower limit exceeds upper limit for {key}')
    if q.get('min_level', 0) > q.get('max_level', math.inf):
        raise ValueError('Minimum level exceeds maximum level')
    for key in ('min_level', 'max_level'):
        if key in q and (type(q[key]) is not int or q[key] < 0):
            raise ValueError('Level limits must be non-negative integers')
    if not isinstance(q.get('fixed', {}), dict) or any(str(k) not in ('0', '1', '2') for k in q.get('fixed', {})):
        raise ValueError('Fixed slots must be 0, 1 or 2')
    for uid in list(q.get('fixed', {}).values()) + q.get('exclude', []):
        if type(uid) is not int:
            raise ValueError('Item IDs must be integers')
    if any(type(r) is not int or not 0 <= r <= 6 for r in q.get('rarities', [])):
        raise ValueError('Rarity must be an integer from 0 to 6')
    if any(key not in RAW_KEYS for key in q.get('require_stats', [])):
        raise ValueError('Unknown required attribute')
    return q


def candidates(dataset, char, q):
    groups = [[], [], []]
    exclude = set(q.get('exclude', []))
    known_ids = {e['id'] for e in dataset['items']}
    if exclude - known_ids:
        raise ValueError('The exclusion list contains an unknown item')
    for e in sorted(dataset['items'], key=lambda e: e['id']):
        if e['id'] in exclude or e.get('enchant_locked'):
            continue
        if e.get('required_role') is not None and e['required_role'] != char['role']:
            continue
        owner = e.get('owner')
        if q['scope'] == 'available' and owner and owner != char['id']:
            continue
        if q['scope'] == 'unequipped' and owner:
            continue
        if q.get('exclude_locked') and e.get('locked'):
            continue
        if q.get('rarities') and e['rarity'] not in q['rarities']:
            continue
        if not q.get('min_level', 0) <= e['level'] <= q.get('max_level', math.inf):
            continue
        if q.get('name', '').casefold() not in (e['name'] + ' ' + e.get('type', '')).casefold():
            continue
        if any(e['stats'].get(key, 0) <= 0 for key in q.get('require_stats', [])):
            continue
        if any(not limits.get('min', -math.inf) <= e['stats'].get(key, 0) <= limits.get('max', math.inf)
               for key, limits in q.get('item_bounds', {}).items()):
            continue
        groups[e['slot']].append(e)
    for slot, uid in q.get('fixed', {}).items():
        slot = int(slot)
        matching = [e for e in groups[slot] if e['id'] == uid]
        if not matching:
            raise ValueError(f'Item {uid} cannot be equipped in the requested slot under these filters')
        groups[slot] = matching
    return groups


def pareto_indices(values):
    """Maximize 1–3 columns. Exact skyline; equal vectors retain first representative."""
    if len(values) == 0:
        return np.array([], dtype=np.int64)
    unique, first = np.unique(values, axis=0, return_index=True)
    order = np.lexsort(tuple(-unique[:, i] for i in reversed(range(unique.shape[1]))))
    a = unique[order]
    if a.shape[1] == 1:
        return first[order[:1]]
    if a.shape[1] == 2:
        prior = np.r_[-np.inf, np.maximum.accumulate(a[:, 1])[:-1]]
        return first[order[a[:, 1] > prior]]
    # Descending first column; query maximum z among previously seen y >= current y.
    y_values = np.unique(a[:, 1])
    ranks = len(y_values) - np.searchsorted(y_values, a[:, 1])
    tree = np.full(len(y_values) + 1, -np.inf)
    keep = []
    for i, rank in enumerate(ranks):
        cursor, best = int(rank), -np.inf
        while cursor > 0:
            best = max(best, tree[cursor])
            cursor -= cursor & -cursor
        z = a[i, 2]
        if best >= z:
            continue
        keep.append(i)
        cursor = int(rank)
        while cursor < len(tree):
            tree[cursor] = max(tree[cursor], z)
            cursor += cursor & -cursor
    return first[order[np.asarray(keep, dtype=np.int64)]]


def search(dataset, query, progress=None):
    start = time.perf_counter()
    q = validate_query(query)
    char = next((c for c in dataset['characters'] if c['id'] == q.get('character_id')), None)
    if char is None:
        raise ValueError('Choose a character present in the inventory')
    groups = candidates(dataset, char, q)
    n0, n1, n2 = sizes = [len(g) for g in groups]
    total = math.prod(sizes)
    if total > MAX_COMBINATIONS:
        raise ValueError(f'Search of {total:,} combinations exceeds the limit of {MAX_COMBINATIONS:,}. Narrow the filters or fix a slot.')
    item_map = {e['id']: e for e in dataset['items']}
    current = evaluate(char['base'], [item_map[i] for i in char['equipped'] if i in item_map])
    keys = [o['key'] for o in q['objectives']]
    directions = np.array([1 if o.get('direction', 'max') == 'max' else -1 for o in q['objectives']])
    scales = np.array([max(abs(current.get(k, 0)), .1 if METRICS[k]['percent'] else 1.) for k in keys])
    weights = np.array([float(o.get('weight', 1)) for o in q['objectives']])
    weights /= weights.sum()
    base = np.array([char['base'].get(k, 0) for k in RAW_KEYS], dtype=float)
    matrices = [np.array([[e['stats'].get(k, 0) for k in RAW_KEYS] for e in g], dtype=float) for g in groups]
    kept_ord = np.array([], dtype=np.int64)
    kept_values = np.empty((0, len(keys)))
    qualified, checked = 0, 0
    for offset in range(0, total, CHUNK_SIZE):
        ordinals = np.arange(offset, min(offset + CHUNK_SIZE, total), dtype=np.int64)
        w, a, t = ordinals // (n1 * n2), (ordinals // n2) % n1, ordinals % n2
        matrix = ((base + matrices[0][w]) + matrices[1][a]) + matrices[2][t]
        stats = {k: matrix[:, i] for i, k in enumerate(RAW_KEYS)}
        valid = np.ones(len(ordinals), dtype=bool)
        for key, bounds in q.get('bounds', {}).items():
            if 'min' in bounds:
                valid &= stats[key] >= float(bounds['min'])
            if 'max' in bounds:
                valid &= stats[key] <= float(bounds['max'])
        values = np.column_stack([stats[k][valid] for k in keys])
        ids = ordinals[valid]
        qualified += len(ids)
        if len(ids):
            vals = np.concatenate((kept_values, values))
            idxs = np.concatenate((kept_ord, ids))
            signed = vals * directions
            if q['mode'] == 'pareto':
                selected = pareto_indices(signed)
            elif q['mode'] == 'weighted':
                score = (signed / scales) @ weights
                selected = np.lexsort((idxs, -score))[:q['top_k']]
            else:
                selected = np.lexsort((idxs, *tuple(-signed[:, i] for i in reversed(range(len(keys))))))[:q['top_k']]
            kept_ord, kept_values = idxs[selected], vals[selected]
        checked += len(ordinals)
        if progress:
            progress({'checked': checked, 'total': total, 'qualified': qualified,
                      'elapsed': time.perf_counter() - start})
    frontier_size = len(kept_ord) if q['mode'] == 'pareto' else None
    if q['mode'] == 'pareto' and len(kept_ord):
        # Display priority follows objective order, never an undisclosed weighted score.
        signed = kept_values * directions
        order = np.lexsort((kept_ord, *tuple(-signed[:, i] for i in reversed(range(len(keys))))))
        kept_ord, kept_values = kept_ord[order[:q['top_k']]], kept_values[order[:q['top_k']]]
    results = []
    for ordinal, values in zip(kept_ord, kept_values):
        e = [groups[0][ordinal // (n1 * n2)], groups[1][(ordinal // n2) % n1], groups[2][ordinal % n2]]
        s = evaluate(char['base'], e)
        row = {'items': [item['id'] for item in e], 'stats': s,
               'delta': {k: s.get(k, 0) - current.get(k, 0) for k in METRICS},
               'borrowed': [item['id'] for item in e if item.get('owner') and item['owner'] != char['id']]}
        if q['mode'] == 'weighted':
            row['score'] = float(((values * directions) / scales) @ weights)
        results.append(row)
    return {'query': q, 'character_id': char['id'],
            'results': results, 'current': current, 'candidate_counts': sizes, 'total': total,
            'checked': checked, 'qualified': qualified, 'complete': checked == total,
            'elapsed': time.perf_counter() - start, 'frontier_size': frontier_size,
            'display_truncated': (frontier_size if frontier_size is not None else qualified) > len(results),
            'scales': dict(zip(keys, scales.tolist()))}
