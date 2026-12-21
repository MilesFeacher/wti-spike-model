# WTI Spike Model: Adversarial Robustness Audit

> Generated 2026-12-21T17:50Z · data through Nov 2026 · walk-forward test Jul 2021 onward

We tried to break our own claim: that adding last month's WTI change to the original model (oil volatility, dollar index, geopolitical risk) catches more spikes. Each rule was set before the test ran.

## Scorecard

| Test | Status | Headline | Plain-English takeaway |
|---|---|---|---|
| 1. Simple-rule benchmark | **PASS** | `AUC 0.81 vs 0.71` | The updated model ranks risky months better than any single-signal rule. The closest rule, ranking months by last month's WTI change, scores 0.71 against the model's 0.81. |
| 2. Permutation and bootstrap | **CAUTION** | `p = 0.005` | When last month's WTI change is shuffled into random noise 200 times, a gain as large as ours shows up in 1 of 200 runs. Resampling the test months, the AUC gain is positive in 90% of draws (90% range -0.03 to +0.21). With six test spikes, that is encouraging but not proof. |
| 3. Leave-one-era-out | **CAUTION** | `3 / 4 eras hold` | We retrained without each spike-heavy period in turn. The updated model stayed ahead in 3 of 4 cases. Without the 2015-16 glut recovery it still ranked months better (AUC 0.74 vs 0.62) but caught 0 spikes to the original's 1, because its probabilities fell below the warning line. |
| 4. Spike-definition sensitivity | **CAUTION** | `3 / 4 definitions` | We redefined a spike as an 8, 10, 12 or 15% jump and refit everything. The updated model ranked months better in 3 of 4 definitions. At 15% it ranked months slightly worse (AUC 0.64 vs 0.70), though it still caught 1 of 4 to the original's 0. |
| 5. Weight x threshold matrix | **PASS** | `Better in 7 / 9` | Across nine combinations of spike weight (4, 8, 12) and warning line (0.40, 0.45, 0.50), the updated model caught more spikes, or the same spikes with fewer false alarms, in 7. It caught fewer in 0. |
| 6. Drop-one-predictor test | **CAUTION** | `1 dead weight` | Removing the dollar index made the model no worse, so it is not earning its place. Removing oil volatility hurt the most (AUC -0.23). |
| 7. Data-revision jitter | **PASS** | `0 / 6 spikes fragile` | FRED and the GPR index revise past values. Across 100 trials nudging every input by about 3%, the model caught between 4 and 5 of the 6 test spikes (5th to 95th percentile). No spike call flipped in more than a quarter of trials. |

**3 pass · 4 caution · 0 fail**

## Test 1: Does it beat simple rules of thumb?

*Rule:* PASS if the updated model's AUC beats the best rule by 0.05 or more; CAUTION if it wins by less; FAIL if a rule ties or wins.

| name | auc |
|---|---|
| Coin flip (base rate) | 0.5 |
| Last month's WTI change | 0.709 |
| Last month's oil volatility (OVX) | 0.681 |
| Last month's geopolitical risk | 0.367 |
| Original model | 0.726 |
| Updated model | 0.8136 |

## Test 2: Could the improvement be luck?

*Rule:* PASS if p < 0.05 and the 90% bootstrap range sits above zero; CAUTION if p < 0.20 or the gain is positive in over 80% of draws; FAIL otherwise.

Stats: `observed_gain` 0.088, `p_value` 0.005, `boot_lo` -0.027, `boot_hi` 0.212, `share_positive` 0.901, `n_perm` 200, `n_boot` 2000

## Test 3: Does one crisis carry the result?

*Rule:* PASS if the updated model beats the original (higher AUC, at least as many spikes caught) with every era removed; CAUTION if one era breaks it; FAIL if two or more do.

| era | spikes_removed | auc_base | auc_new | caught_base | caught_new | fp_new | holds |
|---|---|---|---|---|---|---|---|
| 2008 run-up and crash | 3 | 0.709 | 0.8192 | 4 | 5 | 20 | True |
| 2009 rebound | 4 | 0.7119 | 0.8136 | 2 | 5 | 15 | True |
| 2015-16 glut recovery | 5 | 0.6158 | 0.7401 | 1 | 0 | 9 | False |
| 2020-21 pandemic | 5 | 0.7119 | 0.8164 | 4 | 4 | 19 | True |

## Test 4: Is 10% a lucky cut-off?

*Rule:* PASS if the updated model has the higher AUC under every definition; CAUTION if one fails; FAIL if two or more do.

| spike_pct | test_spikes | auc_base | auc_new | caught_base | caught_new | fp_base | fp_new | wins |
|---|---|---|---|---|---|---|---|---|
| 8 | 12 | 0.555 | 0.6226 | 11 | 11 | 53 | 38 | True |
| 10 | 6 | 0.726 | 0.8136 | 2 | 5 | 18 | 17 | True |
| 12 | 5 | 0.6767 | 0.7433 | 1 | 2 | 15 | 13 | True |
| 15 | 4 | 0.7008 | 0.6434 | 0 | 1 | 10 | 8 | False |

## Test 5: Did we tune the settings to flatter it?

*Rule:* PASS if the updated model is never worse and is better in at least 7 of 9 cells; CAUTION if never worse; FAIL if worse anywhere.

| weight | threshold | caught_base | caught_new | fp_base | fp_new | spikes | better | worse |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.4 | 1 | 2 | 9 | 5 | 6 | True | False |
| 4 | 0.45 | 1 | 1 | 5 | 5 | 6 | False | False |
| 4 | 0.5 | 0 | 0 | 2 | 4 | 6 | False | False |
| 8 | 0.4 | 5 | 5 | 22 | 21 | 6 | True | False |
| 8 | 0.45 | 2 | 5 | 18 | 17 | 6 | True | False |
| 8 | 0.5 | 1 | 4 | 16 | 13 | 6 | True | False |
| 12 | 0.4 | 6 | 6 | 32 | 28 | 6 | True | False |
| 12 | 0.45 | 5 | 6 | 24 | 25 | 6 | True | False |
| 12 | 0.5 | 5 | 5 | 21 | 19 | 6 | True | False |

## Test 6: Is every signal pulling its weight?

*Rule:* PASS if removing any predictor makes the model worse; CAUTION if one predictor is dead weight; FAIL if two or more are.

| predictor | auc_without | caught_without | fp_without | auc_change | dead_weight |
|---|---|---|---|---|---|
| OVXCLS | 0.5819 | 4 | 30 | -0.232 | False |
| DXY | 0.8305 | 5 | 15 | 0.017 | True |
| GPRH | 0.7797 | 5 | 24 | -0.034 | False |
| wti_ret | 0.726 | 2 | 18 | -0.088 | False |

## Test 7: Would small data revisions flip the calls?

*Rule:* PASS if no test spike's call flips in 25% or more of trials; CAUTION if one or two do; FAIL if three or more do.

| date | base_prob | base_call | flip_pct |
|---|---|---|---|
| 2021-10 | 0.472 | caught | 8.0 |
| 2022-01 | 0.529 | caught | 0.0 |
| 2022-02 | 0.659 | caught | 0.0 |
| 2022-03 | 0.602 | caught | 0.0 |
| 2026-03 | 0.559 | caught | 0.0 |
| 2026-09 | 0.37 | missed | 0.0 |

Stats: `auc_p5` 0.797, `auc_p95` 0.828, `caught_p5` 4.0, `caught_p95` 5.0, `n_trials` 100

## Limits

- Six spikes fall in the test window. Every test here is a check on direction, not proof.
- Last month's WTI change was chosen on 2014-2021 data before the test was scored; tests 3 to 7 reuse that choice.
- This is an early-warning prompt for hedging review, not a trading signal.
