"""Synthetic additive attributes for the standalone search example."""

import math


METRICS = {
    'Power': {'percent': False},
    'Focus': {'percent': True},
    'Speed': {'percent': False},
}
RAW_KEYS = tuple(METRICS)


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Expected a finite number')
    return float(value)


def evaluate(base, items):
    """Use the same addition order as the vectorised search."""
    totals = {key: float(base.get(key, 0)) for key in RAW_KEYS}
    for item in items:
        for key in RAW_KEYS:
            totals[key] += float(item['stats'].get(key, 0))
    return totals
