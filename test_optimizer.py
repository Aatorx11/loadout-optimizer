import itertools
import unittest
from unittest.mock import patch

import numpy as np

from optimizer import pareto_indices, search


def fixture():
    items = []
    for slot, rows in enumerate([
        [(10, .0, .0), (0, .3, .0), (0, .0, .5)],
        [(2, .0, .0), (0, .1, .0)],
        [(3, .0, .0), (0, .0, .2)],
    ]):
        for i, (atk, crit, speed) in enumerate(rows):
            items.append({'id': slot * 10 + i, 'slot': slot, 'name': str(i), 'level': 10,
                          'rarity': 3, 'owner': None, 'required_role': None,
                          'enchant_locked': False, 'locked': False,
                          'stats': {'Power': atk, 'Focus': crit, 'Speed': speed}})
    return {'characters': [{'id': 'c', 'role': 1, 'equipped': [0, 10, 20],
                           'base': {'Power': 100., 'Speed': 1., 'Focus': .1}}],
            'items': items}


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.d = fixture()

    def test_full_enumeration_matches_independent_arithmetic(self):
        q = {'character_id': 'c', 'objectives': [{'key': 'Power'}, {'key': 'Focus'}, {'key': 'Speed'}], 'top_k': 12}
        r = search(self.d, q)
        expected = []
        for w, a, t in itertools.product(self.d['items'][:3], self.d['items'][3:5], self.d['items'][5:]):
            attack = 100 + sum(i['stats']['Power'] for i in (w, a, t))
            crit = .1 + sum(i['stats']['Focus'] for i in (w, a, t))
            speed = 1 + sum(i['stats']['Speed'] for i in (w, a, t))
            expected.append(((attack, crit, speed), [w['id'], a['id'], t['id']]))
        expected.sort(key=lambda r: r[0], reverse=True)
        self.assertEqual([x['items'] for x in r['results']], [x[1] for x in expected])
        self.assertEqual(r['checked'], 12)
        self.assertTrue(r['complete'])

    def test_thresholds_fixed_and_excluded(self):
        r = search(self.d, {'character_id': 'c', 'objectives': [{'key': 'Power'}],
                            'bounds': {'Focus': {'min': .2}}, 'fixed': {'2': 20}, 'exclude': [0]})
        self.assertEqual(r['results'][0]['items'], [1, 10, 20])
        self.assertGreaterEqual(r['results'][0]['stats']['Focus'], .2)
        self.assertEqual(r['checked'], 4)

    def test_occupied_and_role_restricted_not_borrowed(self):
        self.d['items'][0]['owner'] = 'other'
        self.d['items'][1]['required_role'] = 2
        r = search(self.d, {'character_id': 'c', 'objectives': [{'key': 'Power'}]})
        self.assertEqual(r['results'][0]['items'][0], 2)
        r = search(self.d, {'character_id': 'c', 'scope': 'all', 'objectives': [{'key': 'Power'}]})
        self.assertEqual(r['results'][0]['items'][0], 0)

    def test_pareto_matches_independent_dominance(self):
        q = {'character_id': 'c', 'mode': 'pareto', 'objectives': [{'key': 'Power'}, {'key': 'Focus'}, {'key': 'Speed'}], 'top_k': 100}
        r = search(self.d, q)
        vectors = [(100 + w['stats']['Power'] + a['stats']['Power'] + t['stats']['Power'],
                    .1 + w['stats']['Focus'] + a['stats']['Focus'] + t['stats']['Focus'],
                    1 + w['stats']['Speed'] + a['stats']['Speed'] + t['stats']['Speed'])
                   for w, a, t in itertools.product(self.d['items'][:3], self.d['items'][3:5], self.d['items'][5:])]
        expected = {v for v in vectors if not any(all(x >= y for x, y in zip(u, v)) and any(x > y for x, y in zip(u, v)) for u in vectors)}
        got = {tuple(round(row['stats'][o['key']], 8) for o in q['objectives']) for row in r['results']}
        self.assertEqual(got, {tuple(round(x, 8) for x in v) for v in expected})

    def test_impossible_and_bad_queries(self):
        r = search(self.d, {'character_id': 'c', 'bounds': {'Focus': {'min': 9}}})
        self.assertEqual(r['results'], [])
        for patch in ({'bounds': {'Focus': {'min': .5, 'max': .1}}},
                      {'fixed': {'0': 99}}, {'objectives': [{'key': 'unknown'}]},
                      {'top_k': -2}, {'mode': 'bad'}, {'bounds': {'Power': {'min': float('nan')}}}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                search(self.d, {'character_id': 'c', **patch})

    def test_weighted_normalizes_against_current_and_minimize(self):
        r = search(self.d, {'character_id': 'c', 'mode': 'weighted',
                            'objectives': [{'key': 'Focus', 'weight': 10}, {'key': 'Power', 'weight': 1}]})
        self.assertEqual(r['results'][0]['items'][:2], [1, 11])
        r = search(self.d, {'character_id': 'c', 'objectives': [{'key': 'Power', 'direction': 'min'}]})
        self.assertEqual(r['results'][0]['stats']['Power'], 100)

    def test_multi_chunk_search_keeps_the_frontier_until_display(self):
        query = {'character_id': 'c', 'mode': 'pareto', 'top_k': 12}
        full = search(self.d, query)
        updates = []
        with patch('optimizer.CHUNK_SIZE', 5):
            short = search(self.d, {**query, 'top_k': 2}, updates.append)
        self.assertEqual([p['checked'] for p in updates], [5, 10, 12])
        self.assertEqual(short['frontier_size'], len(full['results']))
        self.assertEqual(short['results'], full['results'][:2])
        self.assertTrue(short['display_truncated'])

    def test_skyline_matches_exhaustive_comparison_in_all_dimensions(self):
        rng = np.random.default_rng(42)
        for dimensions in (1, 2, 3):
            for _ in range(100):
                # A small range intentionally creates ties and duplicate rows.
                rows = rng.integers(-3, 4, size=(15, dimensions)).astype(float)
                expected = set()
                for i, vector in enumerate(rows):
                    dominates = (rows >= vector).all(axis=1) & (rows > vector).any(axis=1)
                    duplicate = (rows[:i] == vector).all(axis=1).any()
                    if not dominates.any() and not duplicate:
                        expected.add(i)
                self.assertEqual(set(pareto_indices(rows)), expected)


if __name__ == '__main__':
    unittest.main()
