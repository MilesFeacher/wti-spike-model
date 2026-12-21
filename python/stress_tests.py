"""Adversarial stress tests for the WTI spike model.

Seven tests that try to break our own result: that adding last month's WTI change
to the original model (OVX, dollar index, GPR) catches more spikes.

Each test returns PASS, CAUTION or FAIL by a rule written down before it runs,
and the whole set is exported to data/stress_tests.json and outputs/ROBUSTNESS_AUDIT.md.

Run:  python python/stress_tests.py
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from model import (BASE, UPDATED, ROOT, TEST_START, THRESHOLD, WEIGHT, load, score, walk)

RNG = np.random.default_rng(620)
N_PERM = 200
N_BOOT = 2000
N_NOISE = 100

ERAS = {
    "2008 run-up and crash": ("2007-07", "2008-12"),
    "2009 rebound": ("2009-01", "2009-12"),
    "2015-16 glut recovery": ("2015-01", "2016-12"),
    "2020-21 pandemic": ("2020-01", "2021-06"),
}


def mon(d):
    return pd.Timestamp(d + "-01").strftime("%b %Y")


# ---------------------------------------------------------------- 1
def test_1_simple_rules(d, wb, wn):
    """Does the model beat rules a person could apply without any model?"""
    t = d[d.date >= TEST_START]
    rules = {
        "Coin flip (base rate)": 0.5,
        "Last month's WTI change": roc_auc_score(t.spike, t.wti_ret_l1),
        "Last month's oil volatility (OVX)": roc_auc_score(t.spike, t.OVXCLS_l1),
        "Last month's geopolitical risk": roc_auc_score(t.spike, t.GPRH_l1),
    }
    auc_n, auc_b = score(wn)["auc"], score(wb)["auc"]
    best_rule = max(rules, key=rules.get)
    margin = auc_n - rules[best_rule]
    status = "PASS" if margin >= 0.05 else ("CAUTION" if margin > 0 else "FAIL")
    rows = [dict(name=k, auc=round(float(v), 3)) for k, v in rules.items()]
    rows += [dict(name="Original model", auc=auc_b), dict(name="Updated model", auc=auc_n)]
    return dict(
        id=1, title="Does it beat simple rules of thumb?", short="Simple-rule benchmark",
        status=status, headline=f"AUC {auc_n:.2f} vs {rules[best_rule]:.2f}",
        plain=(f"The updated model ranks risky months better than any single-signal rule. "
               f"The closest rule, ranking months by {best_rule[0].lower() + best_rule[1:]}, scores {rules[best_rule]:.2f} "
               f"against the model's {auc_n:.2f}." if margin > 0 else
               f"A single-signal rule ({best_rule}) does as well as the model, so the model adds little."),
        rule="PASS if the updated model's AUC beats the best rule by 0.05 or more; CAUTION if it wins by less; FAIL if a rule ties or wins.",
        rows=rows)


# ---------------------------------------------------------------- 2
def test_2_luck(d, wb, wn):
    """Could the gain be luck? Permutation test plus bootstrap of the AUC gain."""
    obs_gain = score(wn)["auc"] - score(wb)["auc"]
    perm = []
    for _ in range(N_PERM):
        dp = d.copy()
        dp["wti_ret_l1"] = RNG.permutation(dp.wti_ret_l1.values)
        perm.append(score(walk(dp, UPDATED))["auc"] - score(wb)["auc"])
    perm = np.array(perm)
    p = float((perm >= obs_gain).mean())

    yb, pb, pn = wb.spike.values, wb.prob.values, wn.prob.values
    gains = []
    for _ in range(N_BOOT):
        ix = RNG.integers(0, len(yb), len(yb))
        if yb[ix].sum() in (0, len(ix)):
            continue
        gains.append(roc_auc_score(yb[ix], pn[ix]) - roc_auc_score(yb[ix], pb[ix]))
    lo, hi = np.percentile(gains, [5, 95])
    share_pos = float((np.array(gains) > 0).mean())
    status = "PASS" if p < 0.05 and lo > 0 else ("CAUTION" if p < 0.20 or share_pos > 0.8 else "FAIL")
    return dict(
        id=2, title="Could the improvement be luck?", short="Permutation and bootstrap",
        status=status, headline=f"p = {p:.3f}",
        plain=(f"When last month's WTI change is shuffled into random noise {N_PERM} times, a gain as large as ours "
               f"shows up in {int(round(p * N_PERM))} of {N_PERM} runs. Resampling the test months, the AUC gain is positive in "
               f"{share_pos:.0%} of draws (90% range {lo:+.2f} to {hi:+.2f}). With six test spikes, that is "
               f"encouraging but not proof."),
        rule="PASS if p < 0.05 and the 90% bootstrap range sits above zero; CAUTION if p < 0.20 or the gain is positive in over 80% of draws; FAIL otherwise.",
        stats=dict(observed_gain=round(obs_gain, 3), p_value=round(p, 3), boot_lo=round(float(lo), 3),
                   boot_hi=round(float(hi), 3), share_positive=round(share_pos, 3), n_perm=N_PERM, n_boot=N_BOOT))


# ---------------------------------------------------------------- 3
def test_3_leave_era_out(d, wb, wn):
    """Does one crisis carry the result? Drop each spike era from training."""
    rows = []
    for name, (a, b) in ERAS.items():
        mask = ~d.date.between(a, b)
        sb, sn = score(walk(d, BASE, train_mask=mask)), score(walk(d, UPDATED, train_mask=mask))
        rows.append(dict(era=name, spikes_removed=int(d[~mask].spike.sum()),
                         auc_base=sb["auc"], auc_new=sn["auc"], caught_base=sb["tp"], caught_new=sn["tp"],
                         fp_new=sn["fp"], holds=bool(sn["auc"] > sb["auc"] and sn["tp"] >= sb["tp"])))
    n_hold = sum(r["holds"] for r in rows)
    status = "PASS" if n_hold == len(rows) else ("CAUTION" if n_hold >= len(rows) - 1 else "FAIL")
    broke = [r for r in rows if not r["holds"]]
    return dict(
        id=3, title="Does one crisis carry the result?", short="Leave-one-era-out",
        status=status, headline=f"{n_hold} / {len(rows)} eras hold",
        plain=(f"We retrained without each spike-heavy period in turn. The updated model stayed ahead in "
               f"{n_hold} of {len(rows)} cases. "
               + "".join(f"Without the {r['era']} it still ranked months better (AUC {r['auc_new']:.2f} vs "
                         f"{r['auc_base']:.2f}) but caught {r['caught_new']} spike{'s' if r['caught_new'] != 1 else ''} "
                         f"to the original's {r['caught_base']}, because its probabilities fell below the warning line. "
                         for r in broke)).strip(),
        rule="PASS if the updated model beats the original (higher AUC, at least as many spikes caught) with every era removed; CAUTION if one era breaks it; FAIL if two or more do.",
        rows=rows)


# ---------------------------------------------------------------- 4
def test_4_spike_definition(d0):
    """Is 10% a lucky cut-off? Redefine a spike at 8, 12 and 15%."""
    rows = []
    for pct in (8, 10, 12, 15):
        d = load(spike_pct=pct)
        sb, sn = score(walk(d, BASE)), score(walk(d, UPDATED))
        rows.append(dict(spike_pct=pct, test_spikes=sn["tp"] + sn["fn"], auc_base=sb["auc"], auc_new=sn["auc"],
                         caught_base=sb["tp"], caught_new=sn["tp"], fp_base=sb["fp"], fp_new=sn["fp"],
                         wins=bool(sn["auc"] > sb["auc"])))
    n = sum(r["wins"] for r in rows)
    status = "PASS" if n == len(rows) else ("CAUTION" if n >= len(rows) - 1 else "FAIL")
    return dict(
        id=4, title="Is 10% a lucky cut-off?", short="Spike-definition sensitivity",
        status=status, headline=f"{n} / {len(rows)} definitions",
        plain=(f"We redefined a spike as an 8, 10, 12 or 15% jump and refit everything. The updated model ranked "
               f"months better in {n} of {len(rows)} definitions. "
               + "".join(f"At {r['spike_pct']}% it ranked months slightly worse (AUC {r['auc_new']:.2f} vs {r['auc_base']:.2f}), "
                         f"though it still caught {r['caught_new']} of {r['test_spikes']} to the original's {r['caught_base']}. "
                         for r in rows if not r["wins"])).strip(),
        rule="PASS if the updated model has the higher AUC under every definition; CAUTION if one fails; FAIL if two or more do.",
        rows=rows)


# ---------------------------------------------------------------- 5
def test_5_settings(d, wb, wn):
    """Did we tune the weight and warning line to flatter the new model?"""
    rows = []
    for w in (4, 8, 12):
        ob = wb if w == WEIGHT else walk(d, BASE, weight=w)
        on = wn if w == WEIGHT else walk(d, UPDATED, weight=w)
        for t in (0.40, 0.45, 0.50):
            sb, sn = score(ob, t), score(on, t)
            rows.append(dict(weight=w, threshold=t, caught_base=sb["tp"], caught_new=sn["tp"],
                             fp_base=sb["fp"], fp_new=sn["fp"], spikes=sn["tp"] + sn["fn"],
                             better=bool(sn["tp"] > sb["tp"] or (sn["tp"] == sb["tp"] and sn["fp"] < sb["fp"])),
                             worse=bool(sn["tp"] < sb["tp"])))
    nb, nw = sum(r["better"] for r in rows), sum(r["worse"] for r in rows)
    status = "PASS" if nw == 0 and nb >= 7 else ("CAUTION" if nw == 0 else "FAIL")
    return dict(
        id=5, title="Did we tune the settings to flatter it?", short="Weight x threshold matrix",
        status=status, headline=f"Better in {nb} / {len(rows)}",
        plain=(f"Across nine combinations of spike weight (4, 8, 12) and warning line (0.40, 0.45, 0.50), the "
               f"updated model caught more spikes, or the same spikes with fewer false alarms, in {nb}. It caught "
               f"fewer in {nw}."),
        rule="PASS if the updated model is never worse and is better in at least 7 of 9 cells; CAUTION if never worse; FAIL if worse anywhere.",
        rows=rows)


# ---------------------------------------------------------------- 6
def test_6_drop_one(d, wn):
    """Is every signal pulling its weight? Remove each predictor from the updated model."""
    full = score(wn)
    rows = []
    for c in UPDATED:
        s = score(walk(d, [x for x in UPDATED if x != c]))
        rows.append(dict(predictor=c.replace("_l1", ""), auc_without=s["auc"], caught_without=s["tp"],
                         fp_without=s["fp"], auc_change=round(s["auc"] - full["auc"], 3),
                         dead_weight=bool(s["auc"] >= full["auc"] and s["tp"] >= full["tp"])))
    dead = [r["predictor"] for r in rows if r["dead_weight"]]
    status = "PASS" if not dead else ("CAUTION" if len(dead) == 1 else "FAIL")
    names = {"OVXCLS": "oil volatility", "DXY": "the dollar index", "GPRH": "geopolitical risk", "wti_ret": "last month's WTI change"}
    most = min(rows, key=lambda r: r["auc_change"])
    return dict(
        id=6, title="Is every signal pulling its weight?", short="Drop-one-predictor test",
        status=status, headline=(f"{len(dead)} dead weight" if dead else "All contribute"),
        plain=((f"Removing {', '.join(names[x] for x in dead)} made the model no worse, so it is not earning its place. "
                if dead else "Every predictor helps. ") +
               f"Removing {names[most['predictor']]} hurt the most (AUC {most['auc_change']:+.2f})."),
        rule="PASS if removing any predictor makes the model worse; CAUTION if one predictor is dead weight; FAIL if two or more are.",
        rows=rows, full=full)


# ---------------------------------------------------------------- 7
def test_7_noise(d, wn):
    """Would small data revisions flip the calls? Jitter every predictor by up to about 3%."""
    flips = {r.date: 0 for r in wn.itertuples()}
    aucs, caught = [], []
    for _ in range(N_NOISE):
        dn = d.copy()
        for c in UPDATED:
            scale = 0.03 * dn[c].abs().mean()
            dn[c] = dn[c] + RNG.normal(0, scale / 2, len(dn))
        o = walk(dn, UPDATED)
        s = score(o)
        aucs.append(s["auc"]); caught.append(s["tp"])
        for r, f0 in zip(o.itertuples(), wn.flag.values):
            flips[r.date] += int(r.flag != f0)
    spikes = wn[wn.spike == 1]
    rows = [dict(date=r.date, base_prob=round(r.prob, 3), base_call="caught" if r.flag else "missed",
                 flip_pct=round(100 * flips[r.date] / N_NOISE, 1)) for r in spikes.itertuples()]
    fragile = [r for r in rows if r["flip_pct"] >= 25]
    lo, hi = np.percentile(caught, [5, 95])
    status = "PASS" if not fragile else ("CAUTION" if len(fragile) <= 2 else "FAIL")
    return dict(
        id=7, title="Would small data revisions flip the calls?", short="Data-revision jitter",
        status=status, headline=f"{len(fragile)} / {len(rows)} spikes fragile",
        plain=(f"FRED and the GPR index revise past values. Across {N_NOISE} trials nudging every input by about 3%, "
               f"the model caught between {lo:.0f} and {hi:.0f} of the 6 test spikes (5th to 95th percentile). "
               + (f"{len(fragile)} spike call{'s' if len(fragile) != 1 else ''} flipped in a quarter or more of trials: "
                  f"{', '.join(mon(r['date']) for r in fragile)}, which sat close to the warning line."
                  if fragile else "No spike call flipped in more than a quarter of trials.")),
        rule="PASS if no test spike's call flips in 25% or more of trials; CAUTION if one or two do; FAIL if three or more do.",
        rows=rows, stats=dict(auc_p5=round(float(np.percentile(aucs, 5)), 3), auc_p95=round(float(np.percentile(aucs, 95)), 3),
                              caught_p5=float(lo), caught_p95=float(hi), n_trials=N_NOISE))


# ---------------------------------------------------------------- report
def write_markdown(payload):
    T = payload["tests"]
    L = ["# WTI Spike Model: Adversarial Robustness Audit", "",
         f"> Generated {payload['generated']} · data through {mon(payload['data_through'])} · "
         f"walk-forward test {mon(TEST_START)} onward", "",
         "We tried to break our own claim: that adding last month's WTI change to the original model "
         "(oil volatility, dollar index, geopolitical risk) catches more spikes. Each rule was set before the test ran.", "",
         "## Scorecard", "", "| Test | Status | Headline | Plain-English takeaway |", "|---|---|---|---|"]
    for t in T:
        L.append(f"| {t['id']}. {t['short']} | **{t['status']}** | `{t['headline']}` | {t['plain']} |")
    c = payload["summary"]
    L += ["", f"**{c['pass']} pass · {c['caution']} caution · {c['fail']} fail**", ""]
    for t in T:
        L += [f"## Test {t['id']}: {t['title']}", "", f"*Rule:* {t['rule']}", ""]
        rows = t.get("rows")
        if rows:
            keys = list(rows[0].keys())
            L.append("| " + " | ".join(keys) + " |")
            L.append("|" + "---|" * len(keys))
            for r in rows:
                L.append("| " + " | ".join(str(r[k]) for k in keys) + " |")
            L.append("")
        if t.get("stats"):
            L.append("Stats: " + ", ".join(f"`{k}` {v}" for k, v in t["stats"].items()))
            L.append("")
    L += ["## Limits", "",
          "- Six spikes fall in the test window. Every test here is a check on direction, not proof.",
          "- Last month's WTI change was chosen on 2014-2021 data before the test was scored; tests 3 to 7 reuse that choice.",
          "- This is an early-warning prompt for hedging review, not a trading signal."]
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "ROBUSTNESS_AUDIT.md").write_text("\n".join(L) + "\n")


def run_all():
    d = load()
    wb, wn = walk(d, BASE), walk(d, UPDATED)
    tests = []
    for fn, args in [(test_1_simple_rules, (d, wb, wn)), (test_2_luck, (d, wb, wn)),
                     (test_3_leave_era_out, (d, wb, wn)), (test_4_spike_definition, (d,)),
                     (test_5_settings, (d, wb, wn)), (test_6_drop_one, (d, wn)), (test_7_noise, (d, wn))]:
        t = fn(*args)
        print(f"[{t['id']}/7] {t['short']:<30} {t['status']:<8} {t['headline']}")
        tests.append(t)
    payload = dict(generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                   data_through=d.date.iloc[-1], tests=tests,
                   summary={k.lower(): sum(t["status"] == k for t in tests) for k in ("PASS", "CAUTION", "FAIL")})
    (ROOT / "data" / "stress_tests.json").write_text(json.dumps(payload, indent=1, default=float))
    write_markdown(payload)
    return payload


if __name__ == "__main__":
    run_all()
