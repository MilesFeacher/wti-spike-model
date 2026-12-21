# Crude Spike Monitor: predicting WTI crude oil price spikes

A monthly early-warning model for WTI crude oil price spikes, built for airline fuel hedging. Each month it estimates the chance that WTI's average price rises 10% or more, using four signals from the month before: oil volatility (OVX), last month's WTI move, the Geopolitical Risk Index and the broad dollar index.

Built by The Refiners (Miles Feacher, with J'Lyn Bryant and Derrick Day) for ITEC-620 at American University's Kogod School of Business, with Delta Air Lines' fuel hedging as the use case. Refreshes itself monthly; first built with data through November 2026.

**Live site:** `https://<your-github-username>.github.io/<repo-name>/`

## Results at a glance

- **Walk-forward test (Jul 2021 to Nov 2026):** caught 5 of 6 spikes at the 0.45 warning line, AUC 0.81.
- **Hedging stress test (Jul 2009 to Nov 2026):** buying one-month crude calls only in warned months kept 84% of the spike protection of hedging every month for 53% of the premiums, and halved the worst single month. Passed in all five stress windows.
- **Robustness checks:** 3 Pass, 4 Caution, 0 Fail. Details in `outputs/ROBUSTNESS_AUDIT.md`.
- **December 2026 reading:** 31%, below the warning line.

## What's here

| Path | What it is |
|---|---|
| `index.html` | The site (self-contained, no build step) |
| `R/wti_spike_model.R` | Master R script: pulls data from FRED and the GPR index, builds and scores the model |
| `python/fetch_data.py` | Pulls the latest FRED and GPR data into the dataset |
| `python/build_site.py` | Refits the model, reruns the hedging stress test and rebuilds `index.html` |
| `site_src/template.html` | The page template that `build_site.py` fills in |
| `.github/workflows/monthly-refresh.yml` | Runs the monthly refresh and deploys the site |
| `python/model.py` | The model in Python: data loading, walk-forward test, scoring |
| `python/hedge_stress_test.py` | Delta fuel-hedging stress test |
| `python/stress_tests.py` | Seven statistical robustness checks |
| `data/wti_spike_dataset.csv` | Monthly dataset, 2006 to November 2026 |
| `data/hedge_stress_test.json`, `data/stress_tests.json` | Stress test results |
| `data/spike_events.json` | The world event behind each spike month, grouped into episodes |
| `data/site.json` | Data the site uses |
| `outputs/ROBUSTNESS_AUDIT.md` | Full robustness tables and pass rules |

## Run it

R: get a free FRED API key, add `FRED_API_KEY=yourkey` to `~/.Renviron`, then run `R/wti_spike_model.R` in RStudio.

Python (3.10+):

```
pip install -r requirements.txt
FRED_API_KEY=yourkey python python/fetch_data.py   # optional: pull new data
python python/build_site.py                        # rebuild the site
python python/stress_tests.py                      # robustness audit (slower)
```

## Host it on GitHub Pages, with monthly updates

1. Upload these files to a public repo, including the hidden `.github` folder.
2. Settings > Secrets and variables > Actions > New repository secret. Name it `FRED_API_KEY` and paste your free key from FRED.
3. Settings > Pages > Build and deployment > Source: **GitHub Actions**.
4. Actions tab > Monthly refresh > Run workflow, to publish the first version.

After that, the workflow runs on the 6th of every month. It pulls the new month's data, refits the model, reruns the hedging stress test, commits the updated data and redeploys the site. If FRED or the GPR file hasn't posted the new month yet, nothing changes and it tries again next month. If a pull looks incomplete, the dataset is left as it was.

**Two things stay manual:**
- **World-event notes.** When a new spike shows up, the page marks it "note pending." Add a one-sentence note for that month in `data/spike_events.json`.
- **Robustness audit.** Rerun `python python/stress_tests.py` now and then; the page shows the month it was last run.

## Sources

- FRED, Federal Reserve Bank of St. Louis: WTISPLC, OVXCLS, DTWEXBGS
- Caldara, D. and Iacoviello, M. (2022). Measuring Geopolitical Risk. American Economic Review, 112(4)
- Delta Air Lines full-year 2025 results (fuel volume and expense)

## License

MIT. For education, not investment advice.
