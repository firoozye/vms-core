"""Queue-position estimators for an L2 observer, trained on L3 labels.

An estimator keeps one number per resting order: A_hat, the estimated volume
ahead. It sees only what an L2 feed shows (level volume, size of each change,
whether a trade printed) plus the trader's own fills. Updates:

  J  join:    A_hat = level volume before the join (exact when joining at the back)
  A  add:     goes behind; remember its size (for size matching)
  T  trade:   comes off the front: A_hat -= d
  C  cancel:  ambiguous: A_hat -= p * d, with p = P(cancel was ahead | features)
  PT own fill: A_hat = 0 (you know you were at the front)
  after every event: clamp 0 <= A_hat <= (level volume after event) - own size

Models for p (fastest first): pessimistic (0), proportional (A_hat / others),
optimistic (1), lookup table, logistic regression, random Fourier features,
tiny MLP. All are evaluated by replaying the same probes and comparing A_hat
with the L3 truth.

DAgger-style training: features at cancel rows depend on A_hat, which depends
on the model. Pass 0 rolls out with the proportional rule; each later pass
rolls out with the previous model and retrains on all features seen so far.

Usage:
  python estimators.py --train data/queue_labels/AAPL_2026-08-0{3,4,5}.csv \
                       --test  data/queue_labels/AAPL_2026-08-0{6,7}.csv \
                       --out research/queue_position/results/aapl_2026-08
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = [
    "x_hat",
    "match",
    "pending_frac",
    "d_over_q",
    "log_q",
    "dist_ticks",
    "log_age",
    "imb_toward",
    "spread_ticks",
    "log_size",
    "round_lot",
]
TICK = 100
PENDING_CAP = 32  # must match Queue_estimator.pending_cap


# ----------------------------------------------------------------------------- data


@dataclass
class Probes:
    """Rows grouped by probe, as numpy arrays (rows are chronological per probe)."""

    starts: np.ndarray
    kind: np.ndarray
    d: np.ndarray
    q: np.ndarray
    size: np.ndarray
    ahead: np.ndarray
    label: np.ndarray
    t: np.ndarray
    side: np.ndarray
    bbv: np.ndarray
    bav: np.ndarray
    spread: np.ndarray
    dist: np.ndarray


KIND_CODE = {
    "J": 0,
    "A": 1,
    "T": 2,
    "C": 3,
    "PT": 4,
    "PC": 5,
    "X": 6,
    "E": 7,
    "W": 7,
    "H": 8,
}
PRINT_FEATURES = [
    "x_hat",
    "d_over_q",
    "log_d",
    "log_q",
    "depth_match",
    "log_age",
    "imb_toward",
    "spread_ticks",
    "round_lot",
    "dist_ticks",
]


def load(paths) -> Probes:
    """Load label files with compact dtypes (the host may have little memory)."""
    cols = [
        "probe",
        "t_ns",
        "kind",
        "side",
        "d",
        "q_level",
        "probe_size",
        "ahead",
        "label",
        "best_bid",
        "best_bid_vol",
        "best_ask",
        "best_ask_vol",
        "dist_best",
    ]
    dt = {
        "probe": np.int64,
        "t_ns": np.int64,
        "kind": "category",
        "side": np.int8,
        "d": np.int32,
        "q_level": np.int32,
        "probe_size": np.int32,
        "ahead": np.int32,
        "label": np.int8,
        "best_bid": np.int64,
        "best_bid_vol": np.int32,
        "best_ask": np.int64,
        "best_ask_vol": np.int32,
        "dist_best": np.int32,
    }
    frames, offset = [], 0
    for p in paths:
        df = pd.read_csv(p, usecols=cols, dtype=dt)
        df["probe"] += offset  # ids are unique per file only
        offset = int(df["probe"].max()) + 1
        df["kc"] = df["kind"].map(KIND_CODE).astype(np.int8)
        df["spread"] = (df["best_ask"] - df["best_bid"]).astype(np.int32)
        frames.append(df.drop(columns=["kind", "best_bid", "best_ask"]))
    df = pd.concat(frames, ignore_index=True)
    del frames
    df.sort_values(["probe", "t_ns"], kind="stable", inplace=True, ignore_index=True)
    pr = df["probe"].to_numpy()
    starts = np.flatnonzero(np.r_[True, pr[1:] != pr[:-1]])
    return Probes(
        starts=np.r_[starts, len(df)],
        kind=df["kc"].to_numpy(),
        d=df["d"].to_numpy(),
        q=df["q_level"].to_numpy(),
        size=df["probe_size"].to_numpy(),
        ahead=df["ahead"].to_numpy(),
        label=df["label"].to_numpy(),
        t=df["t_ns"].to_numpy(),
        side=df["side"].to_numpy(),
        bbv=df["best_bid_vol"].to_numpy(),
        bav=df["best_ask_vol"].to_numpy(),
        spread=df["spread"].to_numpy(),
        dist=df["dist_best"].to_numpy(),
    )


# ----------------------------------------------------------------------------- models


class ThetaPhi:
    """Two-parameter L2 queue rule: a fraction theta of each cancel and a fraction
    phi of each visible trade at our price is taken from ahead of us.
    theta = "proportional" uses the estimated fraction ahead instead of a constant.
    phi = 1: trades come off the front (FIFO); phi = 0: we only fill when the
    price trades through our level."""

    def __init__(self, theta, phi):
        self.theta, self.phi = theta, phi
        self.name = f"theta={theta},phi={phi}"

    def p(self, f):
        return f[0] if self.theta == "proportional" else self.theta


RULES = ("pessimistic", "proportional", "optimistic", "power2", "power3", "log")


def _sigmoid(s):
    """Numerically stable logistic function."""
    if s >= 0:
        return 1.0 / (1.0 + math.exp(-s))
    e = math.exp(s)
    return e / (1.0 + e)


class Rule:
    """Fixed L2 queue rules. P(cancel ahead) = f(front) / (f(front) + f(back)),
    front/back = estimated volume ahead of / behind us among the other orders.

    pessimistic: never ahead; optimistic: always ahead; proportional: f(x) = x;
    power2/power3: f(x) = x**n; log: f(x) = log(1 + x). The power and log forms
    follow the probabilistic queue models used by L2 backtesters such as
    hftbacktest."""

    def __init__(self, name):
        self.name = name

    def p(self, f):
        if self.name == "pessimistic":
            return 0.0
        if self.name == "optimistic":
            return 1.0
        x = f[0]  # estimated fraction of the other volume that is ahead
        if self.name == "proportional":
            return x
        if self.name in ("power2", "power3"):
            n = 2 if self.name == "power2" else 3
            a, b = x**n, (1.0 - x) ** n
            return a / (a + b) if a + b > 0 else 0.0
        # log: needs volumes in shares (not scale-free)
        others = max(1.0, math.expm1(f[4]) - math.expm1(f[9]))
        a, b = math.log1p(x * others), math.log1p((1.0 - x) * others)
        return a / (a + b) if a + b > 0 else 0.0


class Table:
    """Binned lookup table with Beta smoothing towards the global rate."""

    name = "table"
    X_BINS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    DQ_BINS = np.array([0.05, 0.2])
    DIST_BINS = np.array([0.5, 2.5])

    def _idx(self, f):
        return (
            (int(np.searchsorted(self.X_BINS, f[0])) * 2 + int(f[1] > 0.5)) * 9
            + int(np.searchsorted(self.DQ_BINS, f[3])) * 3
            + int(np.searchsorted(self.DIST_BINS, f[5]))
        )

    def fit(self, X, y, strength=20.0, sample_weight=None):
        if sample_weight is not None:
            X, y = _resample_weighted(X, y, sample_weight)
        n = 6 * 2 * 3 * 3
        idx = np.array([self._idx(f) for f in X])
        pos = np.bincount(idx, weights=y, minlength=n)
        cnt = np.bincount(idx, minlength=n).astype(float)
        prior = y.mean()
        self.tab = (pos + strength * prior) / (cnt + strength)
        return self

    def p(self, f):
        return float(self.tab[self._idx(f)])

    def params(self):
        return {
            "x_bins": self.X_BINS.tolist(),
            "dq_bins": self.DQ_BINS.tolist(),
            "dist_bins": self.DIST_BINS.tolist(),
            "table": self.tab.tolist(),
        }


def _resample_weighted(X, y, sample_weight, seed=0):
    w = np.asarray(sample_weight, dtype=np.float64)
    w = np.maximum(w, 0.0)
    s = w.sum()
    if s <= 0.0:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=len(y), replace=True, p=w / s)
    return X[idx], y[idx]


class Linear:
    """Logistic regression on standardised features.

    Optionally on raw features plus random Fourier features."""

    def __init__(self, name="logistic", rff_dim=0, gamma=0.1, seed=0):
        self.name, self.rff_dim, self.gamma, self.seed = name, rff_dim, gamma, seed

    def _phi(self, Z):
        if self.rff_dim == 0:
            return Z
        # raw features plus random Fourier features: linear part + RBF-kernel part
        return np.hstack(
            [Z, math.sqrt(2.0 / self.rff_dim) * np.cos(Z @ self.W + self.b)]
        )

    def fit(self, X, y, sample_weight=None):
        from sklearn.linear_model import LogisticRegression

        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        if self.rff_dim:
            rng = np.random.default_rng(self.seed)
            self.W = rng.normal(
                0, math.sqrt(2 * self.gamma), (Z.shape[1], self.rff_dim)
            )
            self.b = rng.uniform(0, 2 * math.pi, self.rff_dim)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(
            self._phi(Z), y, sample_weight=sample_weight
        )
        self.w = m.coef_[0]
        self.c = float(m.intercept_[0])
        return self

    def p(self, f):
        z = (np.asarray(f) - self.mu) / self.sd
        if self.rff_dim:
            z = np.concatenate(
                [z, math.sqrt(2.0 / self.rff_dim) * np.cos(z @ self.W + self.b)]
            )
        s = float(z @ self.w) + self.c
        return _sigmoid(s)

    def params(self):
        d = {
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "w": self.w.tolist(),
            "c": self.c,
        }
        if self.rff_dim:
            d.update({"W": self.W.tolist(), "b": self.b.tolist()})
        return d


class TinyMLP:
    name = "mlp16"

    def fit(self, X, y, sample_weight=None):
        from sklearn.neural_network import MLPClassifier

        if sample_weight is not None:
            X, y = _resample_weighted(X, y, sample_weight)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        m = MLPClassifier(
            hidden_layer_sizes=(16,),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            random_state=0,
        ).fit((X - self.mu) / self.sd, y)
        self.W1, self.b1 = m.coefs_[0], m.intercepts_[0]
        self.W2, self.b2 = m.coefs_[1][:, 0], float(m.intercepts_[1][0])
        return self

    def p(self, f):
        z = (np.asarray(f) - self.mu) / self.sd
        h = np.maximum(z @ self.W1 + self.b1, 0.0)
        s = float(h @ self.W2) + self.b2
        return _sigmoid(s)

    def params(self):
        return {
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2,
        }


# ----------------------------------------------------------------------------- rollout


def rollout(P: Probes, model, record=False, prints=None, feed="event"):
    """Replay every probe with [model] deciding cancels. Returns cancel-row features,
    labels and predictions, and the position error before every non-join event.

    Optional model attributes: ``phi`` (share of each trade taken from ahead,
    default 1), ``trades_as_cancels`` (treat trades like cancels, as an L2 model
    that ignores trade prints does), ``stochastic`` with ``rng`` (draw each cancel
    ahead/behind at random instead of subtracting the expectation). With
    ``record`` the estimate, truth and other volume before each event are
    returned too (for Monte Carlo medians).

    ``prints``: a model for trade prints at the order's price (visible trades,
    row kind T, and hidden executions, kind H). When given, every print is
    decided by it, P(print came from ahead), instead of phi; with
    ``feed="event"`` the print's features include whether it matched a depth
    decrease (true for visible trades), with ``feed="conflated"`` that is
    unknown. Without ``prints`` hidden executions are not seen at all."""
    n_c = int((P.kind == 3).sum())
    n_e = int((P.kind != 0).sum())
    stochastic = getattr(model, "stochastic", False)
    rng = getattr(model, "rng", None)
    tac = getattr(model, "trades_as_cancels", False)
    n_p = int(np.isin(P.kind, (2, 8)).sum()) if prints is not None else 0
    XP = np.zeros((n_p, len(PRINT_FEATURES)), np.float32)
    YP = np.zeros(n_p, np.float32)
    PP = np.zeros(n_p, np.float32)
    ip = 0
    if record:
        rec_ahat = np.zeros(n_e, np.float32)
        rec_true = np.zeros(n_e, np.float32)
        rec_oth = np.zeros(n_e, np.float32)
    X = np.zeros((n_c, len(FEATURES)), np.float32)
    Y = np.zeros(n_c, np.float32)
    Pr = np.zeros(n_c, np.float32)
    W = np.zeros(n_c, np.float32)
    err_abs = np.zeros(n_e, np.float32)
    err_rel = np.zeros(n_e, np.float32)
    fill_err = []
    ic = ie = 0
    kind, d, q, size, ahead, label = (
        P.kind.tolist(),
        P.d.tolist(),
        P.q.tolist(),
        P.size.tolist(),
        P.ahead.tolist(),
        P.label.tolist(),
    )
    t, side, bbv, bav, spread, dist = (
        P.t.tolist(),
        P.side.tolist(),
        P.bbv.tolist(),
        P.bav.tolist(),
        P.spread.tolist(),
        P.dist.tolist(),
    )
    starts = P.starts.tolist()
    for s, e in zip(starts[:-1], starts[1:]):
        a_hat = 0.0
        pending: list[int] = []  # sizes of adds since join, oldest first (cap 32)
        pending_vol = 0
        t_join = t[s]
        for r in range(s, e):
            k = kind[r]
            if k == 0:  # J
                a_hat = float(q[r])
                t_join = t[r]
                continue
            if k == 8 or (k == 2 and prints is not None):  # a print at our price
                others = max(1, q[r] - size[r])
                dr = d[r]
                bv, av = (bbv[r], bav[r]) if side[r] == 1 else (bav[r], bbv[r])
                matched = (1.0 if k == 2 else 0.0) if feed == "event" else 0.5
                pf = (
                    a_hat / others,
                    dr / max(1, q[r]),
                    math.log1p(dr),
                    math.log1p(q[r]),
                    matched,
                    math.log1p((t[r] - t_join) / 1e6),
                    (bv - av) / max(1, bv + av),
                    min(10.0, spread[r] / TICK),
                    float(dr % 100 == 0),
                    min(10.0, max(-2.0, dist[r] / TICK)),
                )
                if k == 2:  # error is recorded at visible events only, as before
                    diff = abs(a_hat - ahead[r])
                    err_abs[ie] = diff
                    err_rel[ie] = diff / others
                    if record:
                        rec_ahat[ie], rec_true[ie], rec_oth[ie] = (
                            a_hat,
                            ahead[r],
                            others,
                        )
                    ie += 1
                if prints is None:  # hidden print, not seen without a print model
                    continue
                pp = prints.p(pf)
                XP[ip] = pf
                YP[ip] = label[r] if k == 2 else 0.0
                PP[ip] = pp
                ip += 1
                a_hat -= pp * dr
                q_after = q[r] - dr if k == 2 else q[r]
                a_hat = min(max(a_hat, 0.0), max(0.0, float(q_after - size[r])))
                continue
            if k >= 6:  # X, E: no update
                continue
            others = max(1, q[r] - size[r])
            diff = abs(a_hat - ahead[r])
            err_abs[ie] = diff
            err_rel[ie] = diff / others
            if record:
                rec_ahat[ie], rec_true[ie], rec_oth[ie] = a_hat, ahead[r], others
            ie += 1
            dr = d[r]
            if k == 1:  # A: behind
                if len(pending) >= PENDING_CAP:
                    pending.pop(0)  # same as the OCaml ring buffer
                pending.append(dr)
                pending_vol += dr
                q_after = q[r] + dr
            elif k == 2:  # T: visible trade; fraction phi taken from ahead of us
                if tac:
                    p = model.p((a_hat / others,))
                    if stochastic:
                        p = 1.0 if rng.random() < p else 0.0
                    a_hat -= p * dr
                else:
                    a_hat -= getattr(model, "phi", 1.0) * dr
                q_after = q[r] - dr
            elif k == 3:  # C: ambiguous
                match = 1.0 if dr in pending else 0.0
                bv, av = (bbv[r], bav[r]) if side[r] == 1 else (bav[r], bbv[r])
                f = (
                    a_hat / others,
                    match,
                    min(1.0, pending_vol / others),
                    dr / max(1, q[r]),
                    math.log1p(q[r]),
                    min(10.0, max(-2.0, dist[r] / TICK)),
                    math.log1p((t[r] - t_join) / 1e6),
                    (bv - av) / max(1, bv + av),
                    min(10.0, spread[r] / TICK),
                    math.log1p(size[r]),
                    float(dr % 100 == 0),
                )
                p = model.p(f)
                if stochastic:
                    p = 1.0 if rng.random() < p else 0.0
                X[ic] = f
                Y[ic] = label[r]
                Pr[ic] = p
                W[ic] = dr / others
                ic += 1
                a_hat -= p * dr
                if match:
                    pending.remove(dr)
                    pending_vol -= dr
                q_after = q[r] - dr
            elif k == 4:  # PT: own fill
                fill_err.append(a_hat / others)
                a_hat = 0.0
                q_after = q[r] - dr
            else:  # PC
                q_after = q[r] - dr
            post_size = size[r] - dr if k in (4, 5) else size[r]
            a_hat = min(max(a_hat, 0.0), max(0.0, float(q_after - post_size)))
    out = {
        "X": X[:ic],
        "y": Y[:ic].astype(float),
        "p": Pr[:ic].astype(float),
        "w": W[:ic].astype(float),
        "err_abs": err_abs[:ie],
        "err_rel": err_rel[:ie],
        "fill_err": np.array(fill_err),
    }
    if record:
        out.update(ahat=rec_ahat[:ie], truth=rec_true[:ie], others=rec_oth[:ie])
    if prints is not None:
        out.update(XP=XP[:ip], YP=YP[:ip].astype(float), PP=PP[:ip].astype(float))
    return out


def metrics(res):
    y, p = res["y"], np.clip(res["p"], 1e-6, 1 - 1e-6)
    out = {
        "n_cancels": int(len(y)),
        "position_mae_shares": float(res["err_abs"].mean()),
        "position_mae_frac_of_queue": float(res["err_rel"].mean()),
        "position_err_p90_frac": float(np.quantile(res["err_rel"], 0.9)),
        "ahead_at_own_fill_frac": float(res["fill_err"].mean())
        if len(res["fill_err"])
        else None,
    }
    if len(y):
        out["brier"] = float(np.mean((p - y) ** 2))
        out["logloss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        out["base_rate_ahead"] = float(y.mean())
        if "X" in res and len(res["X"]) == len(y):
            x0 = res["X"][:, 0]
            interior = (x0 > 0.0) & (x0 < 0.9999)
            out["frac_boundary"] = float(1.0 - interior.mean())
            if interior.any():
                yi, pi = y[interior], p[interior]
                out["brier_interior"] = float(np.mean((pi - yi) ** 2))
                out["logloss_interior"] = float(
                    -np.mean(yi * np.log(pi) + (1 - yi) * np.log(1 - pi))
                )
    return out


def simulate_execution_is(
    P: Probes,
    cancel_model,
    print_model=None,
    queue_thresh=0.25,
    wait_ms=2000.0,
    feed="event",
):
    """Evaluate a queue-aware passive-or-cross child-order policy in ticks vs.
    arrival mid-price m_0.

    Each probe rests passively at its limit price p_lim. After wait_ms, if the
    estimator's fraction ahead a_hat / (Q - s) still exceeds queue_thresh (or if
    the touch has moved away while a_hat > 0), the policy cancels and crosses at
    the prevailing opposite quote. Returns mean implementation shortfall (ticks),
    passive fill rate, cross rate, and mean wait time (ms).
    """
    kind, d, q, size = P.kind.tolist(), P.d.tolist(), P.q.tolist(), P.size.tolist()
    t, side, bbv, bav = P.t.tolist(), P.side.tolist(), P.bbv.tolist(), P.bav.tolist()
    spread, dist = P.spread.tolist(), P.dist.tolist()
    starts = P.starts.tolist()
    is_ticks, passive_fills, crosses, waits_ms = [], 0, 0, []
    wait_ns = wait_ms * 1e6
    for s0, e in zip(starts[:-1], starts[1:]):
        a_hat, pending, pending_vol, t_join = 0.0, [], 0, t[s0]
        # Signed offset from p_lim to mid at join: (dist + spread/2) for buy,
        # -(dist + spread/2) for sell? In both cases, side * (p_lim - mid_r) =
        # -(dist[r] + 0.5 * spread[r]) and side * (opp_quote_r - p_lim) =
        # dist[r] + spread[r].
        m0_off = dist[s0] + 0.5 * spread[s0]
        done = False
        for r in range(s0, e):
            k = kind[r]
            if k == 0:
                a_hat, t_join = float(q[r]), t[r]
                continue
            if k == 4:  # filled passively at p_lim
                is_ticks.append((-m0_off) / TICK)
                passive_fills += 1
                waits_ms.append((t[r] - t_join) / 1e6)
                done = True
                break
            if k in (5, 6, 7):  # cancelled / left window / end of day -> cross
                opp_off = dist[r] + spread[r]
                is_ticks.append((opp_off - m0_off) / TICK)
                crosses += 1
                waits_ms.append((t[r] - t_join) / 1e6)
                done = True
                break
            others = max(1, q[r] - size[r])
            dr = d[r]
            bv, av = (bbv[r], bav[r]) if side[r] == 1 else (bav[r], bbv[r])
            if k in (2, 8):
                if k == 8 and print_model is None:
                    continue
                if print_model is None:
                    p = getattr(cancel_model, "phi", 1.0)
                else:
                    matched = (0.0 if k == 8 else 1.0) if feed == "event" else 0.5
                    pf = (
                        a_hat / others,
                        dr / max(1, q[r]),
                        math.log1p(dr),
                        math.log1p(q[r]),
                        matched,
                        math.log1p((t[r] - t_join) / 1e6),
                        (bv - av) / max(1, bv + av),
                        min(10.0, spread[r] / TICK),
                        float(dr % 100 == 0),
                        min(10.0, max(-2.0, dist[r] / TICK)),
                    )
                    p = print_model.p(pf)
                q_after = q[r] - dr if k == 2 else q[r]
                a_hat = min(max(0.0, a_hat - p * dr), max(0.0, float(q_after - size[r])))
            elif k == 1:
                if len(pending) >= PENDING_CAP:
                    pending.pop(0)
                pending.append(dr)
                pending_vol += dr
                q_after = q[r] + dr
                a_hat = min(a_hat, max(0.0, float(q_after - size[r])))
            elif k == 3:
                f = _cancel_features(
                    a_hat, others, dr, pending, pending_vol, q[r],
                    dist[r], t[r], t_join, bv, av, spread[r], size[r],
                )
                a_hat = min(
                    max(0.0, a_hat - cancel_model.p(f) * dr),
                    max(0.0, float(q[r] - dr - size[r])),
                )
                if f[1]:
                    pending.remove(dr)
                    pending_vol -= dr
                q_after = q[r] - dr
            else:
                q_after = q[r]
            others_after = max(1, q_after - size[r])
            elapsed = t[r] - t_join
            if elapsed >= wait_ns and (
                a_hat / others_after > queue_thresh or (dist[r] > 0 and a_hat > 0.0)
            ):
                opp_off = dist[r] + spread[r]
                is_ticks.append((opp_off - m0_off) / TICK)
                crosses += 1
                waits_ms.append(elapsed / 1e6)
                done = True
                break
        if not done:
            r = e - 1
            opp_off = dist[r] + spread[r]
            is_ticks.append((opp_off - m0_off) / TICK)
            crosses += 1
            waits_ms.append((t[r] - t_join) / 1e6)
    n = max(1, len(is_ticks))
    return {
        "orders": int(len(is_ticks)),
        "mean_is_ticks": float(np.mean(is_ticks)) if is_ticks else 0.0,
        "passive_fill_rate": float(passive_fills / n),
        "cross_rate": float(crosses / n),
        "mean_wait_ms": float(np.mean(waits_ms)) if waits_ms else 0.0,
    }


def conflate_snapshots(P: Probes, window_ms: float) -> Probes:
    """Coalesce consecutive add/cancel/trade events for each probe into net depth
    changes per [window_ms] snapshot bucket, to measure how snapshot L2 feeds
    degrade event-by-event size matching."""
    if window_ms <= 0.0:
        return P
    win_ns = int(window_ms * 1e6)
    kind, d, q, size = P.kind.tolist(), P.d.tolist(), P.q.tolist(), P.size.tolist()
    ahead, label, t = P.ahead.tolist(), P.label.tolist(), P.t.tolist()
    side, bbv, bav = P.side.tolist(), P.bbv.tolist(), P.bav.tolist()
    spread, dist = P.spread.tolist(), P.dist.tolist()
    starts = P.starts.tolist()

    out_rows = []
    new_starts = []
    for s0, e in zip(starts[:-1], starts[1:]):
        new_starts.append(len(out_rows))
        r = s0
        while r < e:
            k = kind[r]
            if k not in (1, 2, 3):
                out_rows.append(
                    (k, d[r], q[r], size[r], ahead[r], label[r], t[r],
                     side[r], bbv[r], bav[r], spread[r], dist[r])
                )
                r += 1
                continue
            bucket = t[r] // win_ns
            q0 = q[r]
            net_dv = 0
            net_ahead_dv = 0
            last = r
            while r < e and kind[r] in (1, 2, 3) and (t[r] // win_ns) == bucket:
                if kind[r] == 1:
                    net_dv += d[r]
                else:
                    net_dv -= d[r]
                    if label[r] == 1:
                        net_ahead_dv += d[r]
                last = r
                r += 1
            if net_dv > 0:
                out_rows.append(
                    (1, net_dv, q0, size[last], ahead[last], -1, t[last],
                     side[last], bbv[last], bav[last], spread[last], dist[last])
                )
            elif net_dv < 0:
                abs_dv = -net_dv
                lbl = 1 if net_ahead_dv > (abs_dv // 2) else 0
                out_rows.append(
                    (3, abs_dv, q0, size[last], ahead[last], lbl, t[last],
                     side[last], bbv[last], bav[last], spread[last], dist[last])
                )
    new_starts.append(len(out_rows))
    cols = list(zip(*out_rows)) if out_rows else [[] for _ in range(12)]
    return Probes(
        starts=np.array(new_starts, dtype=np.int64),
        kind=np.array(cols[0], dtype=np.int8),
        d=np.array(cols[1], dtype=np.int32),
        q=np.array(cols[2], dtype=np.int32),
        size=np.array(cols[3], dtype=np.int32),
        ahead=np.array(cols[4], dtype=np.int32),
        label=np.array(cols[5], dtype=np.int8),
        t=np.array(cols[6], dtype=np.int64),
        side=np.array(cols[7], dtype=np.int8),
        bbv=np.array(cols[8], dtype=np.int32),
        bav=np.array(cols[9], dtype=np.int32),
        spread=np.array(cols[10], dtype=np.int32),
        dist=np.array(cols[11], dtype=np.int32),
    )


class PowerK:
    """Databento's probabilistic queue model (docs example "queue-position"):
    P(cancel ahead) at queue fraction x is x**(1/(1+k)) for k < 0, x for k = 0,
    1 - (1-x)**(1/(1-k)) for k > 0; k < 0 biases cancels toward the back. Their
    example uses k = -0.8 and -0.95 (exponents 5 and 20), treats every depth
    decrease (trades included) as a cancel, and reports the median of 100 random
    simulations."""

    def __init__(self, k, trades_as_cancels=False, stochastic=False, seed=0):
        self.k, self.trades_as_cancels, self.stochastic = (
            k,
            trades_as_cancels,
            stochastic,
        )
        self.rng = np.random.default_rng(seed) if stochastic else None
        self.name = f"powerk={k}" + (",trades=cancels" if trades_as_cancels else "")

    def p(self, f):
        x = min(1.0, max(0.0, f[0]))
        if self.k < 0:
            return x ** (1.0 / (1.0 + self.k))
        if self.k > 0:
            return 1.0 - (1.0 - x) ** (1.0 / (1.0 - self.k))
        return x


def monte_carlo_median(P, k, trades_as_cancels, nsims, seed=0):
    """Median over nsims random simulations of the estimate before each event,
    as in Databento's example; returns the same metrics as metrics()."""
    paths, base = [], None
    for i in range(nsims):
        r = rollout(P, PowerK(k, trades_as_cancels, True, seed + i), record=True)
        paths.append(r["ahat"])
        base = r
    med = np.median(np.vstack(paths), axis=0)
    err = np.abs(med - base["truth"])
    rel = err / base["others"]
    return {
        "position_mae_shares": float(err.mean()),
        "position_mae_frac_of_queue": float(rel.mean()),
        "position_err_p90_frac": float(np.quantile(rel, 0.9)),
        "nsims": nsims,
    }


def databento_benchmark(tr, te, nsims=25):
    """Databento's power-law model on our data: as published (k = -0.8, -0.95,
    trades treated as cancels, Monte Carlo median), deterministic expectation,
    with trades from the front, and with k tuned on the training days."""
    res = {}
    for k in (-0.8, -0.95):
        for tac in (True, False):
            m = PowerK(k, tac)
            res[m.name + ",expectation"] = metrics(rollout(te, m))
        res[f"powerk={k},trades=cancels,mc_median"] = monte_carlo_median(
            te, k, True, nsims
        )
    grid = (0.0, -0.4, -0.6, -0.8, -0.9, -0.95, -0.98, -0.99)
    train_err = {k: float(rollout(tr, PowerK(k)).get("err_rel").mean()) for k in grid}
    k_best = min(train_err, key=train_err.get)
    res["tuned"] = {
        "k": k_best,
        "train_mae_frac_by_k": train_err,
        **metrics(rollout(te, PowerK(k_best))),
    }
    return res


class PhiConst:
    """Every print at our price takes a fixed share phi from ahead of us."""

    def __init__(self, phi):
        self.phi, self.name = phi, f"phi={phi}"

    def p(self, f):
        return self.phi


class DepthMatch:
    """Event-level feeds: a print that matches a depth decrease came off the
    front (FIFO); one that does not (hidden) took nothing from the queue."""

    name = "depth_match"

    def p(self, f):
        return f[4]


def train_prints(P, cancel_model, make, feed, passes=2, cap=400_000, seed=0):
    """Fit a print model by DAgger-style passes, with the cancel model fixed."""
    rng = np.random.default_rng(seed)
    X_all, y_all = [], []
    pm = PhiConst(1.0)
    for _ in range(passes):
        r = rollout(P, cancel_model, prints=pm, feed=feed)
        X, y = r["XP"], r["YP"]
        if len(y) > cap // passes:
            i = rng.choice(len(y), cap // passes, replace=False)
            X, y = X[i], y[i]
        X_all.append(X)
        y_all.append(y)
        pm = make().fit(np.vstack(X_all).astype(np.float64), np.concatenate(y_all))
    return pm


def prints_benchmark(tr, te, cancel_model, feed):
    """Print models on top of a fixed cancel model, scored on queue position."""
    res = {}
    r = rollout(te, cancel_model)  # current estimator: hidden prints unseen
    res["prints_unseen(phi=1 on visible)"] = metrics(r)
    for phi in (1.0, 0.5, 0.0):
        r = rollout(te, cancel_model, prints=PhiConst(phi), feed=feed)
        res[f"phi={phi} on all prints"] = metrics(r)
    grid = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    tr_err = {
        g: float(
            rollout(tr, cancel_model, prints=PhiConst(g), feed=feed)["err_rel"].mean()
        )
        for g in grid
    }
    g_best = min(tr_err, key=tr_err.get)
    res["phi tuned"] = {
        "phi": g_best,
        **metrics(rollout(te, cancel_model, prints=PhiConst(g_best), feed=feed)),
    }
    if feed == "event":
        res["depth_match rule"] = metrics(
            rollout(te, cancel_model, prints=DepthMatch(), feed=feed)
        )
    for name, make in (("logistic", lambda: Linear("logistic")), ("mlp16", TinyMLP)):
        pm = train_prints(tr, cancel_model, make, feed)
        r = rollout(te, cancel_model, prints=pm, feed=feed)
        m = metrics(r)
        yp, pp = r["YP"], np.clip(r["PP"], 1e-6, 1 - 1e-6)
        m["print_brier"] = float(np.mean((pp - yp) ** 2))
        m["print_share_from_ahead"] = float(yp.mean())
        res[f"learned print model ({name})"] = m
    return res


def _cancel_features(
    a_hat, others, dr, pending, pending_vol, q, dist, t, t_join, bv, av, spread, size
):
    return (
        a_hat / others,
        1.0 if dr in pending else 0.0,
        min(1.0, pending_vol / others),
        dr / max(1, q),
        math.log1p(q),
        min(10.0, max(-2.0, dist / TICK)),
        math.log1p((t - t_join) / 1e6),
        (bv - av) / max(1, bv + av),
        min(10.0, spread / TICK),
        math.log1p(size),
        float(dr % 100 == 0),
    )


def simulate_fills(P, cancel_model, print_model, feed="event"):
    """Replay each order without knowing its own fills: a print at its price
    fills it when the volume the print takes from ahead exceeds the estimated
    volume ahead, or when trades leave no other volume at the price (trade-
    through: the phi = 0 rule fills only this way). Compare simulated with
    actual fills (rows PT), per order.
    With print_model None, hidden prints are unseen and visible ones are taken
    from the front (the original estimator)."""
    kind, d, q, size = P.kind.tolist(), P.d.tolist(), P.q.tolist(), P.size.tolist()
    t, side, bbv, bav = P.t.tolist(), P.side.tolist(), P.bbv.tolist(), P.bav.tolist()
    spread, dist = P.spread.tolist(), P.dist.tolist()
    starts = P.starts.tolist()
    act, sim, dt = [], [], []
    for s0, e in zip(starts[:-1], starts[1:]):
        a_hat, pending, pending_vol, t_join = 0.0, [], 0, t[s0]
        actual_t = sim_t = None
        for r in range(s0, e):
            k = kind[r]
            if k == 0:
                a_hat, t_join = float(q[r]), t[r]
                continue
            if k in (6, 7):
                break
            others = max(1, q[r] - size[r])
            dr = d[r]
            bv, av = (bbv[r], bav[r]) if side[r] == 1 else (bav[r], bbv[r])
            if k == 4 and actual_t is None:
                actual_t = t[r]
            if k in (2, 4, 8):  # a print at our price (ours or not)
                if k == 8 and print_model is None:
                    continue
                if print_model is None:
                    p = 1.0
                else:
                    matched = (0.0 if k == 8 else 1.0) if feed == "event" else 0.5
                    pf = (
                        a_hat / others,
                        dr / max(1, q[r]),
                        math.log1p(dr),
                        math.log1p(q[r]),
                        matched,
                        math.log1p((t[r] - t_join) / 1e6),
                        (bv - av) / max(1, bv + av),
                        min(10.0, spread[r] / TICK),
                        float(dr % 100 == 0),
                        min(10.0, max(-2.0, dist[r] / TICK)),
                    )
                    p = print_model.p(pf)
                taken = p * dr
                # trade-through: the prints have used up every other order at our
                # price, so we are filled whatever the queue model says
                swept = k != 8 and q[r] - dr <= size[r]
                if (taken > a_hat or swept) and sim_t is None:
                    sim_t = t[r]
                q_after = q[r] - dr if k in (2, 4) else q[r]
                a_hat = min(max(0.0, a_hat - taken), max(0.0, float(q_after - size[r])))
            elif k == 1:
                if len(pending) >= PENDING_CAP:
                    pending.pop(0)
                pending.append(dr)
                pending_vol += dr
            elif k == 3:
                f = _cancel_features(
                    a_hat,
                    others,
                    dr,
                    pending,
                    pending_vol,
                    q[r],
                    dist[r],
                    t[r],
                    t_join,
                    bv,
                    av,
                    spread[r],
                    size[r],
                )
                a_hat = min(max(0.0, a_hat - cancel_model.p(f) * dr), max(0.0, float(q[r] - dr - size[r])))
                if f[1]:
                    pending.remove(dr)
                    pending_vol -= dr
        act.append(actual_t is not None)
        sim.append(sim_t is not None)
        if actual_t is not None and sim_t is not None:
            dt.append(abs(sim_t - actual_t) / 1e9)
    act, sim = np.array(act), np.array(sim)
    tp = int((act & sim).sum())
    prec = tp / max(1, sim.sum())
    rec = tp / max(1, act.sum())
    return {
        "orders": int(len(act)),
        "actual_fill_rate": float(act.mean()),
        "simulated_fill_rate": float(sim.mean()),
        "fill_accuracy": float((act == sim).mean()),
        "fill_precision": float(prec),
        "fill_recall": float(rec),
        "fill_f1": float(2 * prec * rec / max(1e-12, prec + rec)),
        "median_fill_time_error_s": float(np.median(dt)) if dt else None,
    }


def combos_benchmark(tr, te, saved, feed="event", own=None):
    """Every cancel model x print model: position error and fill prediction."""
    grid = (0.0, -0.6, -0.8, -0.9, -0.95, -0.99)
    tr_err = {k: float(rollout(tr, PowerK(k))["err_rel"].mean()) for k in grid}
    k_best = min(tr_err, key=tr_err.get)
    cancels = {
        "pessimistic": Rule("pessimistic"),
        "proportional": Rule("proportional"),
        f"databento k={k_best}": PowerK(k_best),
        "AAPL logistic": saved["logistic"],
        "AAPL MLP": saved["mlp16"],
        **({"own logistic": own["logistic"], "own MLP": own["mlp16"]} if own else {}),
    }
    phi_err = {
        g: float(
            rollout(tr, saved["mlp16"], prints=PhiConst(g), feed=feed)["err_rel"].mean()
        )
        for g in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    }
    phi_best = min(phi_err, key=phi_err.get)
    learned = train_prints(tr, saved["mlp16"], TinyMLP, feed)
    prints = {
        "unseen hidden, phi=1": None,
        "phi=1": PhiConst(1.0),
        "phi=0": PhiConst(0.0),
        f"phi={phi_best} (tuned)": PhiConst(phi_best),
        "learned print MLP": learned,
    }
    res = {}
    for cn, cm in cancels.items():
        for pn, pm in prints.items():
            r = rollout(te, cm, prints=pm, feed=feed)
            res[f"{cn} | {pn}"] = {
                "position_mae_frac_of_queue": float(r["err_rel"].mean()),
                **simulate_fills(te, cm, pm, feed),
            }
            print(f"{cn} | {pn}", json.dumps(res[f"{cn} | {pn}"]), flush=True)
    return res


class Masked:
    """Wrap a model so that one input feature is held at a constant: training and
    prediction then cannot use it (drop-one-feature importance)."""

    def __init__(self, inner, j, value):
        self.inner, self.j, self.value = inner, j, value

    def _mask(self, f):
        f = list(f)
        f[self.j] = self.value
        return f

    def fit(self, X, y):
        X = X.copy()
        X[:, self.j] = self.value
        self.inner.fit(X, y)
        return self

    def p(self, f):
        return self.inner.p(self._mask(f))


def drop_feature(tr, te, feature, passes=2, cap=300_000, seed=0):
    """Retrain the MLP without one feature (or none) and score queue position on
    the test days. Returns position metrics and the Brier score."""
    rng = np.random.default_rng(seed)
    j = None if feature == "none" else FEATURES.index(feature)
    value = None
    X_all, y_all = [], []
    model = Rule("proportional")
    for _ in range(passes):
        r = rollout(tr, model)
        X, y = r["X"], r["y"]
        if len(y) > cap // passes:
            i = rng.choice(len(y), cap // passes, replace=False)
            X, y = X[i], y[i]
        X_all.append(X)
        y_all.append(y)
        Xa = np.vstack(X_all).astype(np.float64)
        if j is None:
            model = TinyMLP().fit(Xa, np.concatenate(y_all))
        else:
            value = float(Xa[:, j].mean()) if value is None else value
            model = Masked(TinyMLP(), j, value).fit(Xa, np.concatenate(y_all))
    return {"dropped": feature, **metrics(rollout(te, model))}


def response_curves(te, model, n=41):
    """P(cancel ahead) from [model] as each top feature varies, for size-matched
    and unmatched cancels, other features at their median over the test cancels;
    plus the fixed rules as functions of the estimated fraction ahead."""
    r = rollout(te, model)
    X = r["X"].astype(np.float64)
    med = np.median(X, axis=0)
    out = {"feature_medians": dict(zip(FEATURES, med.tolist())), "curves": {}}
    lo_hi = {
        f: (float(np.quantile(X[:, k], 0.02)), float(np.quantile(X[:, k], 0.98)))
        for k, f in enumerate(FEATURES)
    }
    lo_hi["x_hat"] = (0.0, 1.0)
    for f in ("x_hat", "pending_frac", "d_over_q", "log_age"):
        k = FEATURES.index(f)
        grid = np.linspace(*lo_hi[f], n)
        for match in (0.0, 1.0):
            ys = []
            for g in grid:
                v = med.copy()
                v[FEATURES.index("match")] = match
                v[k] = g
                ys.append(model.p(tuple(v)))
            out["curves"][f"{f}|match={int(match)}"] = {"x": grid.tolist(), "p": ys}
    xs = np.linspace(0, 1, n)
    out["rules"] = {
        "proportional": xs.tolist(),
        "power3": [(x**3 / (x**3 + (1 - x) ** 3)) if 0 < x < 1 else x for x in xs],
        "databento_k-0.8": [x**5 for x in xs],
        "x": xs.tolist(),
    }
    # empirical check: observed share of cancels ahead by x_hat bin and match
    kx, km = FEATURES.index("x_hat"), FEATURES.index("match")
    edges = np.linspace(0, 1, 11)
    emp = {}
    for match in (0, 1):
        sel = X[:, km] == match
        b = np.clip(np.digitize(X[sel, kx], edges) - 1, 0, 9)
        y = r["y"][sel]
        emp[f"match={match}"] = [
            float(y[b == i].mean()) if (b == i).sum() > 50 else None for i in range(10)
        ]
    out["empirical_by_x_hat"] = {
        "bin_mid": ((edges[:-1] + edges[1:]) / 2).tolist(),
        **emp,
    }
    out["share_matched"] = float((X[:, km] == 1).mean())
    return out


class SizeMatchRule:
    """Deterministic rule from the size-match signal: P(cancel ahead) is one
    constant for cancels whose size matches an add seen since joining (mostly
    those orders leaving, behind us) and another for unmatched cancels. Both
    constants are the observed rates on training days."""

    def __init__(self, p_matched, p_unmatched):
        self.p_matched, self.p_unmatched = p_matched, p_unmatched

    def p(self, f):
        return self.p_matched if f[1] > 0.5 else self.p_unmatched


def size_match_rule(tr, te):
    r = rollout(tr, Rule("proportional"))
    m = r["X"][:, FEATURES.index("match")] > 0.5
    pm, pu = float(r["y"][m].mean()), float(r["y"][~m].mean())
    return {
        "p_matched": pm,
        "p_unmatched": pu,
        "share_matched": float(m.mean()),
        **metrics(rollout(te, SizeMatchRule(pm, pu))),
    }


def load_saved(params_path):
    """Table, logistic and MLP models from a params.json written by this script."""
    P = json.load(open(params_path))["models"]
    tb = Table()
    tb.tab = np.array(P["table"]["table"])
    p = P["logistic"]
    lg = Linear("logistic")
    lg.mu, lg.sd, lg.w, lg.c = (
        np.array(p["mu"]),
        np.array(p["sd"]),
        np.array(p["w"]),
        p["c"],
    )
    p = P["mlp16"]
    ml = TinyMLP()
    ml.mu, ml.sd = np.array(p["mu"]), np.array(p["sd"])
    ml.W1, ml.b1, ml.W2, ml.b2 = (
        np.array(p["W1"]),
        np.array(p["b1"]),
        np.array(p["W2"]),
        p["b2"],
    )
    return {"table": tb, "logistic": lg, "mlp16": ml}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument(
        "--weight-by-impact",
        action="store_true",
        help="weight cancel training rows by d/(Q - s) to match position error",
    )
    ap.add_argument(
        "--theta-phi-grid",
        action="store_true",
        help="evaluate the (theta, phi) rule family on --test only",
    )
    ap.add_argument(
        "--rules-only",
        action="store_true",
        help="evaluate the fixed rules on --test only (no training)",
    )
    ap.add_argument(
        "--max-train",
        type=int,
        default=600000,
        help="cancel rows used for training, over all passes",
    )
    ap.add_argument(
        "--tick",
        type=int,
        default=100,
        help="tick size in price units for the tick features (100 = $0.01; ES 2500)",
    )
    ap.add_argument(
        "--databento-benchmark",
        action="store_true",
        help="Databento's power-law queue model (k tuned on --train), on --test",
    )
    ap.add_argument("--nsims", type=int, default=25, help="Monte Carlo simulations")
    ap.add_argument(
        "--prints-benchmark",
        choices=["event", "conflated"],
        default=None,
        help="model trade prints (visible + hidden) on top of --cancel-params",
    )
    ap.add_argument(
        "--cancel-params",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../weights/aapl_2026-08/params.json",
        ),
    )
    ap.add_argument("--cancel-model", default="mlp16")
    ap.add_argument(
        "--own-params",
        default=None,
        help="params.json of models trained on this market (added to --combos)",
    )
    ap.add_argument(
        "--drop-feature",
        default=None,
        help="retrain the MLP without this feature ('none' = full model); "
        "score queue position on --test",
    )
    ap.add_argument(
        "--size-match-rule",
        action="store_true",
        help="deterministic two-constant size-match rule (rates from --train)",
    )
    ap.add_argument(
        "--response-curves",
        default=None,
        help="params.json: P(cancel ahead) curves of its MLP on --test",
    )
    ap.add_argument(
        "--combos",
        action="store_true",
        help="every cancel model x print model: position error and fill prediction",
    )
    ap.add_argument(
        "--eval-saved",
        default=None,
        help="params.json of trained models: evaluate them (and the rules) on --test",
    )
    a = ap.parse_args(argv)
    global TICK
    TICK = a.tick
    os.makedirs(a.out, exist_ok=True)
    if a.drop_feature:
        res = drop_feature(load(a.train), load(a.test), a.drop_feature)
        print(json.dumps(res), flush=True)
        with open(os.path.join(a.out, f"drop_{a.drop_feature}.json"), "w") as f:
            json.dump(res, f, indent=2)
        return
    if a.size_match_rule:
        res = size_match_rule(load(a.train), load(a.test))
        print(json.dumps(res), flush=True)
        with open(os.path.join(a.out, "size_match_rule.json"), "w") as f:
            json.dump(res, f, indent=2)
        return
    if a.response_curves:
        res = response_curves(load(a.test), load_saved(a.response_curves)["mlp16"])
        with open(os.path.join(a.out, "response_curves.json"), "w") as f:
            json.dump(res, f)
        print("share matched", res["share_matched"], flush=True)
        return
    if a.combos:
        own = load_saved(a.own_params) if a.own_params else None
        res = combos_benchmark(
            load(a.train), load(a.test), load_saved(a.cancel_params), own=own
        )
        with open(os.path.join(a.out, "metrics_combos.json"), "w") as f:
            json.dump(res, f, indent=2)
        return
    if a.prints_benchmark:
        cm = load_saved(a.cancel_params)[a.cancel_model]
        res = prints_benchmark(load(a.train), load(a.test), cm, a.prints_benchmark)
        for n, v in res.items():
            print(n, json.dumps(v), flush=True)
        with open(
            os.path.join(a.out, f"metrics_prints_{a.prints_benchmark}.json"), "w"
        ) as f:
            json.dump(res, f, indent=2)
        return
    if a.databento_benchmark:
        res = databento_benchmark(load(a.train), load(a.test), a.nsims)
        for n, v in res.items():
            print(n, json.dumps(v), flush=True)
        with open(os.path.join(a.out, "metrics_databento.json"), "w") as f:
            json.dump(res, f, indent=2)
        return
    if a.eval_saved:
        te = load(a.test)
        models = {n: Rule(n) for n in ("pessimistic", "proportional")}
        models.update(load_saved(a.eval_saved))
        res = {}
        for n, m in models.items():
            res[n] = metrics(rollout(te, m))
            print(n, json.dumps(res[n]), flush=True)
        with open(os.path.join(a.out, "metrics_saved_models.json"), "w") as f:
            json.dump(res, f, indent=2)
        return
    if a.theta_phi_grid:
        te = load(a.test)
        res = {}
        for theta in (0.0, 0.25, 0.5, 1.0, "proportional"):
            for phi in (0.0, 0.5, 1.0):
                m = ThetaPhi(theta, phi)
                res[m.name] = metrics(rollout(te, m))
                print(m.name, json.dumps(res[m.name]), flush=True)
        with open(os.path.join(a.out, "metrics_theta_phi.json"), "w") as f:
            json.dump(res, f, indent=2)
        return
    if a.rules_only:
        te = load(a.test)
        res = {n: metrics(rollout(te, Rule(n))) for n in RULES}
        for n, v in res.items():
            print(n, json.dumps(v), flush=True)
        with open(os.path.join(a.out, "metrics_rules.json"), "w") as f:
            json.dump(res, f, indent=2)
        return

    t0 = time.time()
    rng = np.random.default_rng(0)

    def cap(X, y, w, n):
        if len(y) <= n:
            return X, y, w
        i = rng.choice(len(y), n, replace=False)
        return X[i], y[i], w[i]

    tr = load(a.train)
    print(
        f"train {len(tr.kind):,} rows / {len(tr.starts) - 1:,} probes "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )
    makers = {
        "table": Table,
        "logistic": lambda: Linear("logistic"),
        "rff64": lambda: Linear("rff64", rff_dim=64),
        "mlp16": TinyMLP,
    }
    fitted = {}
    for name, make in makers.items():
        X_all, y_all, w_all = [], [], []
        model = Rule("proportional")
        for k in range(a.passes):  # DAgger-style passes
            r = rollout(tr, model)
            Xk, yk, wk = cap(r["X"], r["y"], r["w"], a.max_train // a.passes)
            X_all.append(Xk)
            y_all.append(yk)
            w_all.append(wk)
            sw = np.concatenate(w_all) if a.weight_by_impact else None
            model = make().fit(
                np.vstack(X_all).astype(np.float64),
                np.concatenate(y_all),
                sample_weight=sw,
            )
            print(
                f"  {name} pass {k}: {len(yk):,} cancels ({time.time() - t0:.0f}s)",
                flush=True,
            )
        fitted[name] = model
    del tr

    te = load(a.test)
    print(
        f"test {len(te.kind):,} rows / {len(te.starts) - 1:,} probes "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )
    results, params = {}, {}
    for name in RULES:
        results[name] = metrics(rollout(te, Rule(name)))
        print(name, json.dumps(results[name]), flush=True)
    for name, model in fitted.items():
        results[name] = metrics(rollout(te, model))
        params[name] = model.params()
        print(name, json.dumps(results[name]), flush=True)

    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(a.out, "params.json"), "w") as f:
        json.dump({"features": FEATURES, "tick": TICK, "models": params}, f)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
