"""Delta fuel-hedging stress test.

Replays past oil shocks month by month and asks one business question:
if Delta had bought one-month call options on crude only when the model
raised a warning, would it have been protected from price spikes, and at
what cost compared with never hedging or hedging every month?

How each month works (all out of sample, walk-forward from Jul 2009):
  * At the start of month m the model scores the spike risk using only
    data through month m-1.
  * A hedging strategy may buy a one-month at-the-money call on WTI with
    strike = month m-1's average price, covering a share of month m's fuel.
  * Premium is priced with the Black-Scholes at-the-money approximation
    0.4 * sigma * sqrt(1/12) * price, where sigma is last month's OVX
    (the market's own implied oil volatility). So calm months are cheap to
    insure and panicky months are expensive, as in real markets.
  * Payoff = max(price_m - strike, 0) on the hedged barrels.

Costs are converted to a per-gallon crude equivalent (42 gallons per barrel)
and scaled to Delta's 2025 fuel burn of 4,269 million gallons (Delta Q4
2025 earnings release). Jet fuel trades at a spread over crude that this
ignores, so read the dollar figures as crude-driven cost, not jet fuel bills.

Pass rules (fixed before running):
  For each stress window, the model-guided hedge
    (a) PROTECTS: covers at least 50% of the spike-month cost increase
        that an unhedged airline would have absorbed, and
    (b) IS EFFICIENT: has a lower net cost (premiums paid minus payoffs)
        than hedging every month.
  PASS if both hold, CAUTION if one holds, FAIL if neither.

Run:  python python/hedge_stress_test.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model import FINAL, ROOT, THRESHOLD, load, walk  # noqa: E402

ANNUAL_GALLONS_M = 4269          # Delta FY2025, millions of gallons
MONTHLY_GAL_M = ANNUAL_GALLONS_M / 12
HEDGE_SHARE = 0.5                # share of a month's fuel covered when hedging
GAL_PER_BBL = 42
BACKTEST_START = "2009-07"

# name: (start, end, label used in sentences). None as end = latest month.
WINDOWS = {
    "2009-11 recovery and Arab Spring": ("2009-07", "2011-12", "2009 to 2011"),
    "2014-16 crash and rebound": ("2014-07", "2016-12", "2014 to 2016"),
    "2020 pandemic crash and rebound": ("2020-01", "2021-06", "2020 to 2021"),
    "2022 Russia-Ukraine shock": ("2022-01", "2022-12", "2022"),
    "2025 to now": ("2025-01", None, "2025 to now"),
}


def simulate(d, probs, threshold=THRESHOLD, share=HEDGE_SHARE):
    """Month-by-month cost table for three strategies, in $ millions."""
    rows = []
    for _, r in probs.iterrows():
        i = d.index[d.date == r.date][0]
        prev, cur = d.loc[i - 1], d.loc[i]
        S, P = prev.WTISPLC, cur.WTISPLC
        sigma = prev.OVXCLS / 100
        prem_bbl = 0.4 * sigma * np.sqrt(1 / 12) * S
        pay_bbl = max(P - S, 0.0)
        hedged_gal = MONTHLY_GAL_M * share                       # millions of gallons
        to_usd = hedged_gal / GAL_PER_BBL                        # $M per $1/bbl
        overrun = max(P - S, 0.0) * MONTHLY_GAL_M / GAL_PER_BBL  # unhedged extra cost, $M
        warn = r.prob >= threshold
        net_always = (prem_bbl - pay_bbl) * to_usd
        rows.append(dict(
            date=r.date, price=round(P, 2), prev=round(S, 2), ret=round(cur.wti_ret, 2),
            spike=int(cur.spike), prob=round(r.prob, 3), warn=bool(warn),
            premium=round(prem_bbl * to_usd, 2), payoff=round(pay_bbl * to_usd, 2),
            overrun=round(overrun, 2),
            net_never=0.0,
            net_always=round(net_always, 2),
            net_model=round(net_always if warn else 0.0, 2),
        ))
    return rows


def summarize(rows):
    spk = [r for r in rows if r["spike"]]
    overrun = sum(r["overrun"] for r in spk)
    covered_model = sum(r["payoff"] for r in spk if r["warn"])
    covered_always = sum(r["payoff"] for r in spk)
    net_model = sum(r["net_model"] for r in rows)
    net_always = sum(r["net_always"] for r in rows)
    prem_model = sum(r["premium"] for r in rows if r["warn"])
    prem_always = sum(r["premium"] for r in rows)
    worst_never = max([r["overrun"] for r in rows] or [0])
    worst_model = max([r["overrun"] - (r["payoff"] if r["warn"] else 0) for r in rows] or [0])
    return dict(
        months=len(rows), spikes=len(spk), warned=sum(r["warn"] for r in rows),
        spikes_warned=sum(r["warn"] for r in spk),
        spike_overrun=round(overrun, 1),
        covered_model=round(covered_model, 1), covered_always=round(covered_always, 1),
        cover_share_model=round(covered_model / overrun, 3) if overrun else None,
        cover_share_always=round(covered_always / overrun, 3) if overrun else None,
        premium_model=round(prem_model, 1), premium_always=round(prem_always, 1),
        net_model=round(net_model, 1), net_always=round(net_always, 1),
        worst_month_never=round(worst_never, 1), worst_month_model=round(worst_model, 1),
    )


def judge(s):
    """A 50% hedge can at most cover 50% of the overrun, so "covers half of
    what it could" means cover_share >= 0.25 of the full overrun."""
    protects = bool(s["spikes"] == 0 or (s["cover_share_model"] or 0) >= 0.5 * HEDGE_SHARE)
    efficient = bool(s["net_model"] < s["net_always"])
    n = int(protects) + int(efficient)
    return ("PASS" if n == 2 else "CAUTION" if n == 1 else "FAIL"), protects, efficient


def run(d=None, write=True):
    d = load() if d is None else d
    probs = walk(d, FINAL, test_start=BACKTEST_START)
    rows = simulate(d, probs)
    last = d.date.max()

    windows = []
    for name, (a, b, label) in WINDOWS.items():
        b = b or last
        w = [r for r in rows if a <= r["date"] <= b]
        s = summarize(w)
        st, p, e = judge(s)
        windows.append(dict(name=name, label=label, start=a, end=b, status=st, protects=p, efficient=e, **s))
    full = summarize(rows)
    st, p, e = judge(full)

    # Sensitivity: does the answer hold if Delta hedges more or less, or uses
    # a different warning line?
    grid = []
    for share in (0.25, 0.5, 0.75):
        for th in (0.35, 0.45, 0.55):
            g = summarize(simulate(d, probs, threshold=th, share=share))
            grid.append(dict(share=share, threshold=th, net_model=g["net_model"],
                             net_always=g["net_always"], cover=g["cover_share_model"]))

    out = dict(
        data_through=last,
        assumptions=dict(annual_gallons_m=ANNUAL_GALLONS_M, hedge_share=HEDGE_SHARE,
                         backtest_start=BACKTEST_START, threshold=THRESHOLD,
                         source="Delta Air Lines Q4 and full-year 2025 earnings release (Jan 13, 2026)"),
        rule=("For each window: PROTECTS if the model-guided hedge covers at least half of the spike-month "
              "cost increase a 50% hedge could cover (25% of the full increase); EFFICIENT if its net cost is "
              "lower than hedging every month. PASS = both, CAUTION = one, FAIL = neither."),
        overall=dict(status=st, protects=p, efficient=e, **full),
        windows=windows, grid=grid, months=rows,
    )
    if write:
        (ROOT / "data" / "hedge_stress_test.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main():
    out = run()
    print(json.dumps({k: v for k, v in out.items() if k not in ("months",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
