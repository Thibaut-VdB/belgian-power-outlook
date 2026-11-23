"""Belgian Power Outlook – model training and evaluation.

Forecast setup: on day D (after ~13:00) prices are known up to the end of D+1 (last known day L).
We forecast every hour of days L+1 ... L+6 (horizon h = 1..6 days beyond the last published day).
"""
import json, warnings
import numpy as np, pandas as pd, lightgbm as lgb, holidays
warnings.filterwarnings("ignore")

D = "data/"   # put the CSVs from notebook 1 (bpo_data.zip) here
OUT = "models/"
import os; os.makedirs(OUT, exist_ok=True)
TZ = "Europe/Brussels"
TEST_START = pd.Timestamp("2026-08-24", tz=TZ)   # last ~3 months = test
H_MAX = 6

def load(fn, tcol):
    df = pd.read_csv(D + fn)
    df[tcol] = pd.to_datetime(df[tcol], utc=True)
    return df.set_index(tcol).sort_index()

price = load("prices_be_hourly.csv", "ts")["price_eur_mwh"]
grid = load("elia_grid_hourly.csv", "datetime")
wx = load("weather_hist_hourly.csv", "time")
grid["residual_load_mw"] = grid["load_mw"] - grid["wind_mw"] - grid["solar_mw"]  # NaN where solar missing

idx = pd.date_range(price.index.min(), price.index.max(), freq="1h", tz="UTC")
df = pd.DataFrame(index=idx)
df["price"] = price.reindex(idx)
df = df.join(grid).join(wx)

# ---- weather aggregates (Belgian averages) ----
locs = ["brussels", "antwerp", "liege"]
df["temp"] = df[[f"{l}_temperature_2m" for l in locs]].mean(axis=1)
df["wind_onshore"] = df[[f"{l}_wind_speed_100m" for l in locs]].mean(axis=1)
df["wind_offshore"] = df["offshore_wind_speed_100m"]
df["radiation"] = df[[f"{l}_shortwave_radiation" for l in locs]].mean(axis=1)
df["cloud"] = df[[f"{l}_cloud_cover" for l in locs]].mean(axis=1)
df["wind_offshore_cubed"] = np.clip(df["wind_offshore"], 0, 45) ** 3 / 1e4  # rough power-curve shape
df["heating_degrees"] = np.clip(15 - df["temp"], 0, None)

# ---- calendar (local time) ----
loc = df.index.tz_convert(TZ)
be_hol = holidays.Belgium(years=range(2022, 2028))
df["hour"] = loc.hour
df["dow"] = loc.dayofweek
df["month"] = loc.month
df["doy_sin"] = np.sin(2 * np.pi * loc.dayofyear / 365.25)
df["doy_cos"] = np.cos(2 * np.pi * loc.dayofyear / 365.25)
df["holiday"] = pd.Series(loc.date, index=df.index).map(lambda d: d in be_hol).astype(int)
df["weekend_or_hol"] = ((df["dow"] >= 5) | (df["holiday"] == 1)).astype(int)
df["local_date"] = pd.Series(loc.normalize().tz_localize(None), index=df.index)
df["trend"] = (df.index - df.index[0]).days / 365.25

WX = ["temp", "heating_degrees", "wind_onshore", "wind_offshore", "wind_offshore_cubed", "radiation", "cloud"]
CAL = ["hour", "dow", "month", "doy_sin", "doy_cos", "holiday", "weekend_or_hol"]

# ===================== Stage A: residual load from weather + calendar =====================
A_FEATS = WX + CAL + ["trend"]
a = df.dropna(subset=["residual_load_mw"])
a_train = a[a.index < TEST_START]
pA = dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
          feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1)

# out-of-fold predictions for the training period (blocked folds), model on full train for test/live
df["resload_pred"] = np.nan
folds = np.array_split(np.arange(len(a_train)), 6)
for f in folds:
    tr = np.setdiff1d(np.arange(len(a_train)), f)
    m = lgb.train(pA, lgb.Dataset(a_train[A_FEATS].iloc[tr], a_train["residual_load_mw"].iloc[tr]), 600)
    df.loc[a_train.index[f], "resload_pred"] = m.predict(a_train[A_FEATS].iloc[f])
modelA = lgb.train(pA, lgb.Dataset(a_train[A_FEATS], a_train["residual_load_mw"]), 600)
rest = df.index[(df.index >= TEST_START) | df["resload_pred"].isna()]
rest = rest[rest >= TEST_START]
df.loc[rest, "resload_pred"] = modelA.predict(df.loc[rest, A_FEATS])
# fill any training gaps (e.g. hours without Elia data) with the full model
gap = df["resload_pred"].isna()
df.loc[gap, "resload_pred"] = modelA.predict(df.loc[gap, A_FEATS])

a_test = a[a.index >= TEST_START]
stageA_mae = float(np.mean(np.abs(modelA.predict(a_test[A_FEATS]) - a_test["residual_load_mw"])))
stageA_mae_naive = float(np.mean(np.abs(a_test["residual_load_mw"] - a_test["residual_load_mw"].shift(168)).dropna()))
print(f"Stage A test MAE residual load: {stageA_mae:.0f} MW (naive last-week: {stageA_mae_naive:.0f} MW), "
      f"test hours with Elia data: {len(a_test)}")

# ===================== Stage B: price, stacked over horizons =====================
# daily price stats per local day
daily = df.groupby("local_date")["price"].agg(["mean", "min", "max"])
p = df["price"]
lag168 = p.shift(168); lag336 = p.shift(336); lag504 = p.shift(504); lag672 = p.shift(672)

rows = []
for h in range(1, H_MAX + 1):
    t = df.copy()
    t["h"] = h
    t["last_known_date"] = t["local_date"] - pd.Timedelta(days=h)
    # price at same local hour on the last known day: shift by 24*h hours (DST edge cases ignored)
    t["p_same_hour_last_known"] = p.shift(24 * h)
    t["p_last_known_day_mean"] = t["last_known_date"].map(daily["mean"])
    t["p_last_known_day_min"] = t["last_known_date"].map(daily["min"])
    t["p_last_known_day_max"] = t["last_known_date"].map(daily["max"])
    roll7 = daily["mean"].rolling(7).mean()
    t["p_last7d_mean"] = t["last_known_date"].map(roll7)
    t["p_same_hour_last_week"] = lag168
    t["p_how_4w_mean"] = pd.concat([lag168, lag336, lag504, lag672], axis=1).mean(axis=1)
    rows.append(t)
S = pd.concat(rows)
S = S.dropna(subset=["price", "p_same_hour_last_known", "p_last7d_mean", "p_how_4w_mean"])

# Prices shift in level over time (gas, season). Trees can't extrapolate beyond levels seen in training,
# so the model predicts the deviation from the recent price level, and price features are relative too.
LAGS = ["p_same_hour_last_known", "p_last_known_day_mean", "p_last_known_day_min", "p_last_known_day_max",
        "p_same_hour_last_week", "p_how_4w_mean"]
S["level"] = S["p_last7d_mean"]
dvar = df.groupby("local_date")["price"].var()
vol7 = np.sqrt(dvar.rolling(7).mean())
S["vol"] = S["last_known_date"].map(vol7)
for c in LAGS:
    S[c + "_rel"] = S[c] - S["level"]
S["y_rel"] = S["price"] - S["level"]
B_FEATS = ["h", "resload_pred", "level", "vol"] + WX + CAL + [c + "_rel" for c in LAGS]

tr = S[S.index < TEST_START - pd.Timedelta(days=H_MAX)]
te = S[S.index >= TEST_START]
val_start = TEST_START - pd.Timedelta(days=120)
tr_fit, tr_val = tr[tr.index < val_start - pd.Timedelta(days=H_MAX)], tr[tr.index >= val_start]

pB = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)

def fit(obj, alpha=None):
    params = dict(pB, objective=obj, **({"alpha": alpha} if alpha else {}))
    m = lgb.train(params, lgb.Dataset(tr_fit[B_FEATS], tr_fit["y_rel"]), 3000,
                  valid_sets=[lgb.Dataset(tr_val[B_FEATS], tr_val["y_rel"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    n = m.best_iteration
    # refit on all training data with the chosen number of rounds
    return lgb.train(params, lgb.Dataset(tr[B_FEATS], tr["y_rel"]), n), n, m

m50, n50, m50_cal = fit("l1")          # median forecast (robust to spikes)

# Conformal-style uncertainty band: residuals on the calibration window (unseen by m50_cal),
# scaled by recent price volatility so the band widens automatically in volatile regimes.
# Rolling-origin backtest over the 12 months before the test set (4 quarterly refits) so the
# calibration covers several market regimes, not just one window.
cal_parts = []
for q in range(4, 0, -1):
    q_start = TEST_START - pd.Timedelta(days=91 * q)
    q_end = q_start + pd.Timedelta(days=91)
    fit_set = S[S.index < q_start - pd.Timedelta(days=H_MAX)]
    m_q = lgb.train(dict(pB, objective="l1"), lgb.Dataset(fit_set[B_FEATS], fit_set["y_rel"]), n50)
    part = S[(S.index >= q_start) & (S.index < q_end)].copy()
    part["pred_cal"] = part["level"] + m_q.predict(part[B_FEATS])
    cal_parts.append(part)
cal = pd.concat(cal_parts)
cal["z"] = (cal["price"] - cal["pred_cal"]) / cal["vol"]
print(f"calibration backtest MAE (12 months before test): {np.mean(np.abs(cal['price'] - cal['pred_cal'])):.1f}")
band_q = cal.groupby("h")["z"].quantile([0.1, 0.9]).unstack()
print("band quantiles (in units of recent volatility):"); print(band_q.round(2))
print("Stage B rounds (median):", n50)

te = te.copy()
te["pred"] = te["level"] + m50.predict(te[B_FEATS])
te["p10"] = te["pred"] + te["h"].map(band_q[0.1]) * te["vol"]
te["p90"] = te["pred"] + te["h"].map(band_q[0.9]) * te["vol"]
te["base_persist"] = te["p_same_hour_last_known"]
te["base_lastweek"] = te["p_same_hour_last_week"]
te["base_4w"] = te["p_how_4w_mean"]

# single-stage comparison (no Stage A feature)
B1 = [f for f in B_FEATS if f != "resload_pred"]
m1 = lgb.train(dict(pB, objective="l1"), lgb.Dataset(tr[B1], tr["y_rel"]), n50)
te["pred_single"] = te["level"] + m1.predict(te[B1])

# ===================== evaluation =====================
models = {"Model (two-stage)": "pred", "Model (single-stage)": "pred_single",
          "Same hour, last known day": "base_persist", "Same hour, last week": "base_lastweek",
          "4-week hour-of-week average": "base_4w"}

def cheapest_hit(g, col, k=4):
    pred_k = set(g.nsmallest(k, col)["hour"]); act_k = set(g.nsmallest(k, "price")["hour"])
    regret = g.loc[g["hour"].isin(pred_k), "price"].mean() - g.loc[g["hour"].isin(act_k), "price"].mean()
    return len(pred_k & act_k) / k, regret

res = {}
for name, col in models.items():
    e = te["price"] - te[col]
    hits = [cheapest_hit(g, col) for _, g in te.groupby(["local_date", "h"]) if len(g) >= 20]
    res[name] = dict(MAE=float(e.abs().mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                     cheapest4_overlap=float(np.mean([x[0] for x in hits])),
                     cheapest4_regret=float(np.mean([x[1] for x in hits])),
                     MAE_by_h={int(h): float(v) for h, v in e.abs().groupby(te["h"]).mean().items()})
res_df = pd.DataFrame({k: {m: v[m] for m in ["MAE", "RMSE", "cheapest4_overlap", "cheapest4_regret"]}
                       for k, v in res.items()}).T
print(res_df.round(2))
print(pd.DataFrame({k: v["MAE_by_h"] for k, v in res.items()}).round(1))
cov = float(((te["price"] >= te["p10"]) & (te["price"] <= te["p90"])).mean())
print(f"10-90% band coverage on test: {cov:.1%} (target 80%)")

# ===================== SHAP (native LightGBM contributions) =====================
contrib = m50.predict(te[B_FEATS], pred_contrib=True)
shap_imp = pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=B_FEATS).sort_values(ascending=False)
print("Mean |SHAP| (EUR/MWh):"); print(shap_imp.round(2).head(15))

# ===================== save =====================
modelA.save_model(OUT + "stageA.txt"); m50.save_model(OUT + "stageB_p50.txt")
band_q.to_csv(OUT + "band_quantiles.csv")
keep = ["level", "price", "pred", "p10", "p90", "pred_single", "base_persist", "base_lastweek", "base_4w", "h", "hour", "local_date"]
te[keep].to_csv(OUT + "test_predictions.csv")
pd.DataFrame(contrib[:, :-1], columns=B_FEATS, index=te.index).assign(h=te["h"].values).to_parquet(OUT + "test_shap.parquet")
meta = dict(A_FEATS=A_FEATS, B_FEATS=B_FEATS, WX=WX, CAL=CAL, test_start=str(TEST_START),
            stageA_mae=stageA_mae, stageA_mae_naive=stageA_mae_naive, band_coverage=cov,
            results=res, shap_importance=shap_imp.to_dict())
json.dump(meta, open(OUT + "metrics.json", "w"), indent=2, default=str)
print("saved")
