"""Shared forecasting logic for Belgian Power Outlook (mirrors model.py exactly)."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, holidays, requests

TZ = "Europe/Brussels"
HERE = Path(__file__).parent
MODELS = HERE / "models"
LOCS = {"brussels": (50.85, 4.35), "antwerp": (51.22, 4.40), "liege": (50.63, 5.57), "offshore": (51.60, 2.90)}
WX_VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover"]
TREND_ORIGIN = pd.Timestamp("2022-12-31 23:00", tz="UTC")
H_MAX = 6
LAGS = ["p_same_hour_last_known", "p_last_known_day_mean", "p_last_known_day_min", "p_last_known_day_max",
        "p_same_hour_last_week", "p_how_4w_mean"]

FRIENDLY = {
    "h": "Days ahead", "resload_pred": "Residual load (demand − wind − solar)", "level": "Recent price level (7-day avg)",
    "vol": "Recent price volatility", "temp": "Temperature", "heating_degrees": "Heating demand (cold)",
    "wind_onshore": "Onshore wind", "wind_offshore": "Offshore wind", "wind_offshore_cubed": "Offshore wind power",
    "radiation": "Sunshine (solar radiation)", "cloud": "Cloud cover", "hour": "Hour of day", "dow": "Day of week",
    "month": "Month", "doy_sin": "Season", "doy_cos": "Season (2)", "holiday": "Public holiday",
    "weekend_or_hol": "Weekend / holiday", "p_same_hour_last_known_rel": "Same hour, last published day",
    "p_last_known_day_mean_rel": "Last published day: average", "p_last_known_day_min_rel": "Last published day: minimum",
    "p_last_known_day_max_rel": "Last published day: maximum", "p_same_hour_last_week_rel": "Same hour, one week earlier",
    "p_how_4w_mean_rel": "Typical price for this hour of the week (4 weeks)",
}


# ------------------------------------------------------------------ features
def weather_features(wx: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=wx.index)
    locs = ["brussels", "antwerp", "liege"]
    out["temp"] = wx[[f"{l}_temperature_2m" for l in locs]].mean(axis=1)
    out["wind_onshore"] = wx[[f"{l}_wind_speed_100m" for l in locs]].mean(axis=1)
    out["wind_offshore"] = wx["offshore_wind_speed_100m"]
    out["radiation"] = wx[[f"{l}_shortwave_radiation" for l in locs]].mean(axis=1)
    out["cloud"] = wx[[f"{l}_cloud_cover" for l in locs]].mean(axis=1)
    out["wind_offshore_cubed"] = np.clip(out["wind_offshore"], 0, 45) ** 3 / 1e4
    out["heating_degrees"] = np.clip(15 - out["temp"], 0, None)
    return out


def calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    loc = idx.tz_convert(TZ)
    years = range(loc.year.min() - 1, loc.year.max() + 2)
    be_hol = holidays.Belgium(years=years)
    out = pd.DataFrame(index=idx)
    out["hour"] = loc.hour
    out["dow"] = loc.dayofweek
    out["month"] = loc.month
    out["doy_sin"] = np.sin(2 * np.pi * loc.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * loc.dayofyear / 365.25)
    out["holiday"] = [int(d in be_hol) for d in loc.date]
    out["weekend_or_hol"] = ((out["dow"] >= 5) | (out["holiday"] == 1)).astype(int)
    out["local_date"] = loc.normalize().tz_localize(None)
    out["trend"] = (idx - TREND_ORIGIN).days / 365.25
    return out


# ------------------------------------------------------------------ models
class Forecaster:
    def __init__(self, path=MODELS):
        self.A = lgb.Booster(model_file=str(path / "stageA.txt"))
        self.B = lgb.Booster(model_file=str(path / "stageB_p50.txt"))
        self.band = pd.read_csv(path / "band_quantiles.csv", index_col=0)
        self.band.columns = [float(c) for c in self.band.columns]
        self.meta = json.load(open(path / "metrics.json"))
        self.A_FEATS, self.B_FEATS = self.meta["A_FEATS"], self.meta["B_FEATS"]

    def build(self, prices: pd.Series, wx: pd.DataFrame, last_known=None):
        """prices: hourly UTC-indexed €/MWh (history). wx: hourly UTC-indexed raw weather for target hours.
        Returns feature frame for all target hours on local days last_known+1 ... last_known+6."""
        prices = prices.sort_index()
        full = pd.date_range(prices.index.min(), prices.index.max(), freq="1h", tz="UTC")
        p = prices.reindex(full)
        cal_p = calendar_features(full)
        daily = p.groupby(cal_p["local_date"]).agg(["mean", "min", "max", "var"])
        if last_known is None:  # last local day with (nearly) complete prices
            counts = p.groupby(cal_p["local_date"]).count()
            last_known = counts[counts >= 23].index.max()
        last_known = pd.Timestamp(last_known)
        L = daily.loc[:last_known]

        X = weather_features(wx).join(calendar_features(wx.index))
        X["h"] = (X["local_date"] - last_known).dt.days
        X = X[(X["h"] >= 1) & (X["h"] <= H_MAX)].copy()

        def at(ts):
            return p.reindex(ts).to_numpy()
        X["p_same_hour_last_known"] = at(X.index - pd.to_timedelta(24 * X["h"], unit="h"))
        X["p_last_known_day_mean"] = L["mean"].iloc[-1]
        X["p_last_known_day_min"] = L["min"].iloc[-1]
        X["p_last_known_day_max"] = L["max"].iloc[-1]
        X["level"] = L["mean"].iloc[-7:].mean()
        X["vol"] = np.sqrt(L["var"].iloc[-7:].mean())
        lw = [at(X.index - pd.Timedelta(hours=168 * k)) for k in (1, 2, 3, 4)]
        X["p_same_hour_last_week"] = lw[0]
        X["p_how_4w_mean"] = np.nanmean(np.vstack(lw), axis=0)
        for c in LAGS:
            X[c + "_rel"] = X[c] - X["level"]
        X["resload_pred"] = self.A.predict(X[self.A_FEATS])
        X.attrs["last_known"] = last_known
        return X

    def predict(self, X: pd.DataFrame):
        out = X.copy()
        out["resload_pred"] = self.A.predict(out[self.A_FEATS])
        out["pred"] = out["level"] + self.B.predict(out[self.B_FEATS])
        out["p10"] = out["pred"] + out["h"].map(self.band[0.1]) * out["vol"]
        out["p90"] = out["pred"] + out["h"].map(self.band[0.9]) * out["vol"]
        return out

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        c = self.B.predict(X[self.B_FEATS], pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=self.B_FEATS, index=X.index).assign(_base=c[:, -1])


# ------------------------------------------------------------------ live data
def _get(url, params, tries=3, timeout=60):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                time.sleep(5 * (i + 1)); continue
            r.raise_for_status()
            return r
        except Exception as e:
            last = e; time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def fetch_prices(days_back=40) -> pd.Series:
    today = pd.Timestamp.now(tz=TZ).normalize()
    start = (today - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
    end = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    j = _get("https://api.energy-charts.info/price", {"bzn": "BE", "start": start, "end": end}).json()
    s = pd.Series(j["price"], index=pd.to_datetime(j["unix_seconds"], unit="s", utc=True), dtype=float)
    return s.resample("1h").mean().dropna()


def fetch_weather_forecast(days=9) -> pd.DataFrame:
    frames = []
    for name, (lat, lon) in LOCS.items():
        h = _get("https://api.open-meteo.com/v1/forecast",
                 {"latitude": lat, "longitude": lon, "hourly": ",".join(WX_VARS), "timezone": "UTC",
                  "forecast_days": days, "past_days": 1}).json()["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df.set_index("time").add_prefix(name + "_"))
    return pd.concat(frames, axis=1)


def load_demo():
    d = HERE / "demo"
    pr = pd.read_csv(d / "prices.csv", index_col=0)
    pr.index = pd.to_datetime(pr.index, utc=True)
    wx = pd.read_csv(d / "weather_forecast.csv", index_col=0)
    wx.index = pd.to_datetime(wx.index, utc=True)
    return pr.iloc[:, 0], wx
