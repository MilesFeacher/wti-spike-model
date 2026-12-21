"""Rebuild every number on the site from data/wti_spike_dataset.csv.

Steps
  1. Fit the final model on all months and score next month's spike risk.
  2. Rerun the walk-forward test and the Delta hedging stress test.
  3. Write data/site.json and rebuild index.html from site_src/template.html.

The robustness audit (python/stress_tests.py) is slower and is rerun by hand;
the page shows the month it was last run.

Run:  python python/build_site.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from model import DATA, FINAL, ROOT, fit, load, score, walk  # noqa: E402
import hedge_stress_test  # noqa: E402


def next_month(ym):
    p = pd.Period(ym, freq="M") + 1
    return str(p)


def main():
    d = load()
    raw = pd.read_csv(DATA)
    raw = raw[raw.date <= d.date.max()]
    last, prev = raw.iloc[-1], raw.iloc[-2]
    through = last.date

    # 1. next month's reading, with each signal's pull relative to a typical month
    m = fit(d, FINAL)
    x = np.array([[last.OVXCLS, last.DXY, last.GPRH, (last.WTISPLC / prev.WTISPLC - 1) * 100]])
    p = float(m.predict_proba(x)[0, 1])
    contrib = m.coef_[0] * (x[0] - d[FINAL].mean().values)

    # 2. tests
    test = score(walk(d, FINAL))
    hedge = hedge_stress_test.run(d)

    events = json.loads((ROOT / "data" / "spike_events.json").read_text())["episodes"]
    robust = json.loads((ROOT / "data" / "stress_tests.json").read_text())

    site = dict(
        data_through=through,
        outlook=dict(month=next_month(through), p=round(p, 3)),
        latest=dict(wti=round(float(last.WTISPLC), 2), ret=round(float(x[0, 3]), 2), ovx=round(float(last.OVXCLS), 2),
                    dxy=round(float(last.DXY), 2), gpr=round(float(last.GPRH), 1)),
        median=dict(ovx=round(float(d.OVXCLS.median()), 2), gpr=round(float(d.GPRH.median()), 1),
                    dxy=round(float(d.DXY.median()), 2)),
        contrib=dict(zip(["ovx", "dxy", "gpr", "ret"], [round(float(c), 3) for c in contrib])),
        n_rows=int(len(d)), n_spikes=int(d.spike.sum()),
        test=dict(tp=test["tp"], fn=test["fn"], fp=test["fp"], auc=test["auc"]),
        hist=[[r.date, round(float(r.WTISPLC), 2), round(float(r.wti_ret), 2), int(r.spike)] for r in d.itertuples()],
        months=[[r["date"], r["price"], r["ret"], r["spike"], r["prob"], r["premium"], r["payoff"], r["overrun"]]
                for r in hedge["months"]],
        windows=[{k: w[k] for k in ("name", "label", "start", "end", "status", "spikes", "spikes_warned",
                                    "cover_share_model", "net_model", "net_always", "premium_model",
                                    "premium_always", "worst_month_never", "worst_month_model")}
                 for w in hedge["windows"]],
        overall=hedge["overall"],
        tests={t["id"]: t["status"] for t in robust["tests"]},
        robust_through=robust["data_through"],
        events=events,
        delta=dict(gallons_m=4269, price_gal=2.30, fuel_exp_m=9819, share_opex=0.17),
    )
    (ROOT / "data" / "site.json").write_text(json.dumps(site, separators=(",", ":")))

    # 3. page
    tpl = (ROOT / "site_src" / "template.html").read_text()
    (ROOT / "index.html").write_text(tpl.replace("__DATA__", json.dumps(site, separators=(",", ":"))))

    pending = [r[0] for r in site["hist"] if r[3] and not any(r[0] in e["months"] for e in events)]
    print(f"Site rebuilt through {through}. {site['outlook']['month']} spike chance: {int(site['outlook']['p'] * 100 + 0.5)}%.")
    if pending:
        print("Spikes without a world-event note: " + ", ".join(pending))


if __name__ == "__main__":
    main()
