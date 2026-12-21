"""Download the latest monthly data and update data/wti_spike_dataset.csv.

Sources
  FRED (Federal Reserve Bank of St. Louis), monthly averages:
    WTISPLC  WTI spot price            OVXCLS   CBOE crude oil volatility (OVX)
    DTWEXBGS broad dollar index (DXY)  VIXCLS, T10Y2Y, INDPRO, DCOILBRENTEU (context)
  Caldara & Iacoviello Geopolitical Risk Index, historical series GPRH.

Needs a free FRED API key in the FRED_API_KEY environment variable
(https://fred.stlouisfed.org/docs/api/api_key.html). In GitHub Actions it comes
from a repository secret, so it never appears in the code.

Safety: the file is only replaced if the new pull covers at least as many
months as the current file and every core series is present. Otherwise the
script exits with an error and nothing changes.

Run:  FRED_API_KEY=yourkey python python/fetch_data.py
"""
import io
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "wti_spike_dataset.csv"
START = "2006-01-01"
FRED = {"WTISPLC": "WTISPLC", "OVXCLS": "OVXCLS", "DXY": "DTWEXBGS", "VIXCLS": "VIXCLS",
        "T10Y2Y": "T10Y2Y", "INDPRO": "INDPRO", "DCOILBRENTEU": "DCOILBRENTEU"}
CORE = ["WTISPLC", "OVXCLS", "DXY", "GPRH"]
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
COLS = ["date", "WTISPLC", "OVXCLS", "DXY", "GPRH", "VIXCLS", "T10Y2Y", "INDPRO", "DCOILBRENTEU"]


def fred_series(series_id, key, get=requests.get):
    r = get("https://api.stlouisfed.org/fred/series/observations", timeout=60, params=dict(
        series_id=series_id, api_key=key, file_type="json", frequency="m",
        aggregation_method="avg", observation_start=START))
    r.raise_for_status()
    obs = r.json()["observations"]
    s = pd.Series({o["date"][:7]: (float(o["value"]) if o["value"] not in (".", "") else None) for o in obs},
                  dtype="float64")
    return s


def gpr_series(get=requests.get):
    r = get(GPR_URL, timeout=120)
    r.raise_for_status()
    g = pd.read_excel(io.BytesIO(r.content))
    g["date"] = pd.to_datetime(g["month"]).dt.strftime("%Y-%m")
    return g.set_index("date")["GPRH"].astype(float)


def build(key, get=requests.get):
    cols = {name: fred_series(sid, key, get) for name, sid in FRED.items()}
    cols["GPRH"] = gpr_series(get)
    df = pd.DataFrame(cols)
    df.index.name = "date"
    df = df[df.index >= START[:7]].sort_index().reset_index()
    # keep months up to the last one where every core series is reported
    complete = df.dropna(subset=CORE)
    df = df[df.date <= complete.date.max()]
    for c in ["WTISPLC", "VIXCLS", "DCOILBRENTEU"]:
        df[c] = df[c].round(2)
    df["DXY"] = df["DXY"].round(4)
    df["GPRH"] = df["GPRH"].round(4)
    return df[COLS]


def main():
    key = os.environ.get("FRED_API_KEY")
    if not key:
        sys.exit("FRED_API_KEY is not set.")
    new = build(key)
    old = pd.read_csv(OUT) if OUT.exists() else None
    if old is not None and (len(new) < len(old) or new.date.max() < old.date.max()):
        sys.exit(f"New pull ends {new.date.max()} ({len(new)} rows), older than the current file "
                 f"({old.date.max()}, {len(old)} rows). Leaving the dataset unchanged.")
    if new[CORE].tail(24).isna().any().any():
        sys.exit("A core series has gaps in the last two years. Leaving the dataset unchanged.")
    new.to_csv(OUT, index=False)
    print(f"Dataset updated through {new.date.max()} ({len(new)} rows).")


if __name__ == "__main__":
    main()
