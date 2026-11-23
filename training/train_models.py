"""Belgian Power Outlook – final model training and evaluation (uses dataset.py)."""
from dataset import *

tr = S[S.index < TEST_START - pd.Timedelta(days=H_MAX)]
te = S[S.index >= TEST_START]
val_start = TEST_START - pd.Timedelta(days=120)
tr_fit, tr_val = tr[tr.index < val_start - pd.Timedelta(days=H_MAX)], tr[tr.index >= val_start]

TUNED_ROUNDS = None
pB = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)
if os.environ.get("USE_TUNED") and os.path.exists(OUT + "comparison.json"):
    tuned = json.load(open(OUT + "comparison.json"))["tuned_params"]
    pB = {k: v for k, v in tuned.items() if k != "objective"}
    TUNED_ROUNDS = json.load(open(OUT + "comparison.json"))["tuned_rounds"]
    print("using tuned LightGBM params:", pB)

def fit(obj, alpha=None):
    params = dict(pB, objective=obj, **({"alpha": alpha} if alpha else {}))
    m = lgb.train(params, lgb.Dataset(tr_fit[B_FEATS], tr_fit["y_rel"]), 3000,
                  valid_sets=[lgb.Dataset(tr_val[B_FEATS], tr_val["y_rel"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    n = TUNED_ROUNDS or m.best_iteration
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
# 15-month replay for the savings calculator: 12 months walk-forward + test period
bt_wf = cal[["price", "pred_cal", "p_how_4w_mean", "h", "hour", "local_date"]].rename(
    columns={"pred_cal": "pred", "p_how_4w_mean": "base_4w"})
bt_te = te[["price", "pred", "base_4w", "h", "hour", "local_date"]]
pd.concat([bt_wf, bt_te]).to_csv(OUT + "backtest.csv")
keep = ["level", "price", "pred", "p10", "p90", "pred_single", "base_persist", "base_lastweek", "base_4w", "h", "hour", "local_date"]
te[keep].to_csv(OUT + "test_predictions.csv")
pd.DataFrame(contrib[:, :-1], columns=B_FEATS, index=te.index).assign(h=te["h"].values).to_parquet(OUT + "test_shap.parquet")
meta = dict(A_FEATS=A_FEATS, B_FEATS=B_FEATS, WX=WX, CAL=CAL, test_start=str(TEST_START),
            stageA_mae=stageA_mae, stageA_mae_naive=stageA_mae_naive, band_coverage=cov,
            results=res, shap_importance=shap_imp.to_dict())
json.dump(meta, open(OUT + "metrics.json", "w"), indent=2, default=str)
print("saved")
