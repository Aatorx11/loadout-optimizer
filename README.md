# Loadout Lab

Which combinations are worth considering when gaining power costs focus? This Python sample searches every eligible combination across three equipment slots and returns the trade-offs. A combination survives if no other one matches or beats it on every objective and improves at least one.

This is an extract from my local equipment planner, developed with AI assistance. My focus was on how players specify constraints, compare competing goals and check how much of the inventory the search covered.

## Try a small inventory

Use Python 3.12 with NumPy. From this directory, run `python -m pip install -r requirements.txt` and then `python -m unittest -v test_optimizer`.

```python
from optimizer import search
from test_optimizer import fixture

result = search(fixture(), {
    "character_id": "c",
    "mode": "pareto",
    "objectives": [{"key": "Power"}, {"key": "Focus"}],
    "top_k": 2,
})
print(result["checked"], result["frontier_size"])
print([row["items"] for row in result["results"]])
```

The search checks 12 combinations and finds four distinct trade-offs. The display limit shows two, ordered by power and then focus. Their item IDs are `[0, 10, 20]` and `[0, 11, 20]`. Changing the display limit leaves the search intact.

## How the search works

- In [optimizer.py](optimizer.py), `candidates` applies ownership, fixed-slot and item filters. `search` translates consecutive integers into three slot indices, evaluates up to 32,768 combinations at a time and applies final attribute bounds.
- For Pareto ranking, `pareto_indices` merges each batch with the surviving results. For three objectives, it sorts by the first and uses a Fenwick tree to track the best third value among entries that meet the second threshold. Equal objective vectors keep the first representative.
- The same search also supports strict priority ordering and weighted scores. Memory use grows with the retained frontier, which can be large if many choices trade one attribute for another. A query over 200 million combinations is rejected before enumeration.

## Scope and checks

The extract keeps the planner's filtering, enumeration and ranking logic. [rules.py](rules.py) supplies three synthetic additive attributes in place of the original scoring model. Error messages have been translated and application-specific output fields removed. The input is a prepared inventory with unique IDs and finite scores. The importer, player data, user interface and combat simulator are excluded.

All eight [tests](test_optimizer.py) passed on Python 3.12 with NumPy 2.3.5. Six adapt the original optimiser tests. Two additional tests force a search across batch boundaries and compare the Pareto results with exhaustive pairwise checks on 300 seeded matrices. These checks cover the sample scoring model only.
