"""WTI spike model: data loading, walk-forward test and scoring.

Spike  = month where the WTI spot price (monthly average) rises 10% or more.
Model  = weighted logistic regression on one-month-lagged signals,
         8:1 weight on spike months, 0.45 warning line,
         expanding-window walk-forward test from Jul 2021.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "wti_spike_dataset.csv"

TEST_START = "2021-07"
START = "2007-07"
WEIGHT = 8
THRESHOLD = 0.45
SPIKE_PCT = 10.0

BASE = ["OVXCLS_l1", "DXY_l1", "GPRH_l1"]
UPDATED = BASE + ["wti_ret_l1"]   # the final model
FINAL = UPDATED


def load(spike_pct=SPIKE_PCT, path=DATA):
    d = pd.read_csv(path)
    d["wti_ret"] = d.WTISPLC.pct_change() * 100
    d["spike"] = (d.wti_ret >= spike_pct).astype(int)
    for c in ["OVXCLS", "DXY", "GPRH"]:
        d[c + "_l1"] = d[c].shift(1)
    d["wti_ret_l1"] = d.wti_ret.shift(1)
    d = d[d.date >= START].dropna(subset=UPDATED + ["wti_ret"]).reset_index(drop=True)
    return d


def fit(train, cols, weight=WEIGHT):
    w = np.where(train.spike == 1, weight, 1)
    m = LogisticRegression(C=1e6, max_iter=5000)
    m.fit(train[cols].values, train.spike.values, sample_weight=w)
    return m


def walk(d, cols, weight=WEIGHT, test_start=TEST_START, train_mask=None):
    """Fit on every earlier month only, predict the next one."""
    out = []
    for i in np.where(d.date >= test_start)[0]:
        tr = d.iloc[:i]
        if train_mask is not None:
            tr = tr[np.asarray(train_mask)[:i]]
        m = fit(tr, cols, weight)
        out.append(float(m.predict_proba(d.iloc[[i]][cols].values)[0, 1]))
    o = d[d.date >= test_start][["date", "wti_ret", "spike"]].copy()
    o["prob"] = out
    o["flag"] = (o.prob >= THRESHOLD).astype(int)
    return o.reset_index(drop=True)


def score(o, threshold=THRESHOLD):
    f = (o.prob >= threshold).astype(int)
    y = o.spike
    tp = int(((f == 1) & (y == 1)).sum()); fp = int(((f == 1) & (y == 0)).sum())
    fn = int(((f == 0) & (y == 1)).sum()); tn = int(((f == 0) & (y == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                recall=round(tp / max(tp + fn, 1), 4),
                precision=round(tp / max(tp + fp, 1), 4),
                auc=round(float(roc_auc_score(y, o.prob)), 4) if 0 < y.sum() < len(y) else None)


if __name__ == "__main__":
    d = load()
    print(len(d), "rows,", int(d.spike.sum()), "spikes")
    print("final model:", score(walk(d, FINAL)))
