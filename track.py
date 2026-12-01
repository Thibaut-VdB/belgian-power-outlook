"""Live track record for Belgian Power Outlook.

Run once a day (GitHub Actions, after the next day's prices are published around 13:00):
    python track.py
It saves the forecast the app makes *right now* to track/forecasts.csv, so it can later be compared with
the prices that really happened. Forecasts are only ever added, never changed afterwards.
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
TRACK = HERE / "track" / "forecasts.csv"
COLS = ["issued_at", "last_known", "target", "h", "pred", "p10", "p90", "base_persist"]


def log_today():
    from core import Forecaster, fetch_prices, fetch_weather_forecast
    fc = Forecaster()
    prices, wx = fetch_prices(), fetch_weather_forecast()
    X = fc.predict(fc.build(prices, wx))
    lk = X.attrs["last_known"].strftime("%Y-%m-%d")
    new = pd.DataFrame({
        "issued_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "last_known": lk,
        "target": X.index.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "h": X["h"].astype(int).values,
        "pred": X["pred"].round(2).values, "p10": X["p10"].round(2).values, "p90": X["p90"].round(2).values,
        "base_persist": X["p_same_hour_last_known"].round(2).values,
    })[COLS]
    TRACK.parent.mkdir(exist_ok=True)
    old = pd.read_csv(TRACK) if TRACK.exists() else pd.DataFrame(columns=COLS)
    if lk in set(old["last_known"].astype(str)):
        print(f"Forecast from last published day {lk} already logged; nothing added.")
        return 0
    pd.concat([old, new]).to_csv(TRACK, index=False)
    print(f"Logged {len(new)} hourly forecasts (last published day {lk}, targets "
          f"{new['target'].iloc[0]} → {new['target'].iloc[-1]}).")
    return len(new)


def evaluate(prices: pd.Series, path: Path = TRACK):
    """Join logged forecasts with actual prices. prices: hourly, UTC-indexed €/MWh."""
    if not path.exists():
        return None
    t = pd.read_csv(path)
    if t.empty:
        return None
    # match on the exact UTC instant; both sides set to the same time precision first
    # (live prices come in seconds, the log in microseconds, and pandas 3 does not match those)
    t["target"] = pd.to_datetime(t["target"], utc=True).dt.as_unit("ns")
    pr = prices.sort_index()
    pr = pr[~pr.index.duplicated()]
    pr.index = pd.DatetimeIndex(pr.index).tz_convert("UTC").as_unit("ns")
    t["actual"] = pr.reindex(pd.DatetimeIndex(t["target"])).to_numpy()
    return t


def summary(prices: pd.Series, tz="Europe/Brussels", path: Path = TRACK):
    t = evaluate(prices, path)
    if t is None:
        return None
    r = lambda x, n=1: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)
    ev = t.dropna(subset=["actual"])
    issues = sorted(t["last_known"].astype(str).unique())
    out = dict(started=pd.Timestamp(t["issued_at"].min()).tz_convert(tz).strftime("%d %b %Y"),
               n_issues=len(issues), n_logged=int(len(t)), n_eval=int(len(ev)),
               first_target=t["target"].min().tz_convert(tz).strftime("%a %d %b"))
    if ev.empty:
        return out
    e_m, e_b = (ev["actual"] - ev["pred"]).abs(), (ev["actual"] - ev["base_persist"]).abs()
    inband = ((ev["actual"] >= ev["p10"]) & (ev["actual"] <= ev["p90"])).mean()
    by_h = []
    for h, g in ev.groupby("h"):
        by_h.append(dict(h=int(h), n=int(len(g)), mae=r((g["actual"] - g["pred"]).abs().mean()),
                         mae_base=r((g["actual"] - g["base_persist"]).abs().mean())))
    out.update(mae=r(e_m.mean()), mae_base=r(e_b.mean()), coverage=r(inband * 100, 0), by_h=by_h)
    # cheapest-4-hours check per target day, using the most recent forecast for that day
    loc = ev.assign(day=ev["target"].dt.tz_convert(tz).dt.strftime("%Y-%m-%d"))
    days = []
    for d, g in loc.groupby("day"):
        g = g[g["h"] == g["h"].min()]
        if len(g) < 20:
            continue
        pick, best = g.nsmallest(4, "pred"), g.nsmallest(4, "actual")
        days.append(dict(day=pd.Timestamp(d).strftime("%a %d %b"), h=int(g["h"].iloc[0]),
                         mae=r((g["actual"] - g["pred"]).abs().mean()),
                         hit=int(len(set(pick["target"]) & set(best["target"]))),
                         extra=r(pick["actual"].mean() - best["actual"].mean())))
    out["days"] = days
    # chart: actual vs forecast for every evaluated hour, per horizon
    loc = loc.sort_values("target")
    out["series"] = {str(h): dict(t=[x.tz_convert(tz).isoformat() for x in g["target"]],
                                  actual=[r(v) for v in g["actual"]], pred=[r(v) for v in g["pred"]],
                                  p10=[r(v) for v in g["p10"]], p90=[r(v) for v in g["p90"]])
                     for h, g in loc.groupby("h")}
    return out


if __name__ == "__main__":
    log_today()
