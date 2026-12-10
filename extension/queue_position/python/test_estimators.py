"""Synthetic unit tests for estimators.py and universality.py."""

import os
import tempfile
import numpy as np
import pandas as pd

import estimators as E
import universality as U


def make_synthetic_probes():
    # Probe 0: joins at 400 with own_size 100, add 150, cancel 150 (behind), trade 400 (own fill)
    # Probe 1: joins at 300 with own_size 100, cancel 100 (ahead), cancel 100 (behind), ends
    rows = [
        # probe 0
        (0, 0, "J", 1, 0, 400, 100, 400, 0, 10000, 500, 10100, 500, 0),
        (0, 1_000_000, "A", 1, 150, 500, 100, 400, 0, 10000, 650, 10100, 500, 0),
        (0, 2_000_000, "C", 1, 150, 650, 100, 400, 0, 10000, 650, 10100, 500, 0),
        (0, 3_000_000, "PT", 1, 100, 500, 100, 0, 1, 10000, 500, 10100, 500, 0),
        # probe 1
        (1, 0, "J", 1, 0, 300, 100, 300, 0, 10000, 400, 10100, 500, 0),
        (1, 5_000_000_000, "C", 1, 100, 400, 100, 300, 1, 10000, 400, 10100, 500, 0),
        (1, 6_000_000_000, "C", 1, 50, 300, 100, 200, 0, 10000, 300, 10100, 500, 0),
        (1, 7_000_000_000, "E", 1, 0, 250, 100, 200, 0, 10000, 250, 10100, 500, 0),
    ]
    cols = [
        "probe", "t_ns", "kind", "side", "d", "q_level", "probe_size",
        "ahead", "label", "best_bid", "best_bid_vol", "best_ask", "best_ask_vol", "dist_best",
    ]
    return pd.DataFrame(rows, columns=cols)


def main():
    df = make_synthetic_probes()
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "probes.csv")
        df.to_csv(p, index=False)
        P = E.load([p])

        res = E.rollout(P, E.Rule("proportional"))
        assert "w" in res and len(res["w"]) == len(res["y"])
        m = E.metrics(res)
        assert "brier_interior" in m and "frac_boundary" in m
        assert 0.0 <= m["frac_boundary"] <= 1.0

        # Test weighted fitting across Table, Linear, TinyMLP
        X = np.tile(res["X"], (20, 1)).astype(np.float64)
        y = np.tile(res["y"], 20)
        w = np.tile(res["w"], 20)
        for model in (E.Table(), E.Linear("logistic"), E.TinyMLP()):
            model.fit(X, y, sample_weight=w)
            p_pred = model.p(res["X"][0])
            assert 0.0 <= p_pred <= 1.0

        # Test simulate_fills (with clamp) and simulate_execution_is
        sf = E.simulate_fills(P, E.Rule("pessimistic"), None)
        assert sf["orders"] == 2
        is_res = E.simulate_execution_is(P, E.Rule("pessimistic"), wait_ms=2000.0)
        assert is_res["orders"] == 2
        assert abs(is_res["passive_fill_rate"] + is_res["cross_rate"] - 1.0) < 1e-9

        # Test universality.stats sentinel filtering
        df_sent = df.copy()
        df_sent.loc[0, "best_ask"] = 9999999999
        p_sent = os.path.join(tmp, "sent.csv")
        df_sent.to_csv(p_sent, index=False)
        st = U.stats([p_sent])
        assert st["mean_spread_ticks"] < 5.0
        assert "cancel_to_trade_ratio" in st and "realised_vol_step" in st
    print("test_estimators: all passed")


if __name__ == "__main__":
    main()
