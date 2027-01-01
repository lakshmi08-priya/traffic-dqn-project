import pandas as pd
import pytest

from evaluation.evaluate import summarise


def test_summarise_percent_improvement():
    rows = []
    for ctrl, wait in [("fixed_best", 20.0), ("dqn_best", 15.0)]:
        for seed in (0, 1):
            rows.append({"scenario": "x", "controller": ctrl, "seed": seed, "mean_wait": wait,
                         "mean_queue": wait, "mean_travel_time": wait, "throughput": 100,
                         "vehicles_left": 5, "ns_green_share": 0.5})
    _, imp = summarise(pd.DataFrame(rows))
    assert imp.loc[0, "wait_improvement_%"] == pytest.approx(25.0)
    assert imp.loc[0, "throughput_change_%"] == pytest.approx(0.0)