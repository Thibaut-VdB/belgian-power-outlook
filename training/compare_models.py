"""Model comparison with walk-forward validation (4 quarterly folds before the test set) + final test.

Models: Ridge (linear), LightGBM (baseline params), LightGBM (Optuna-tuned), MLP neural network, ensemble.
All models predict the deviation from the recent 7-day price level (y_rel).
"""
import json, time
import optuna
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from dataset import *

optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = int(os.environ.get("N_TRIALS", 25))
CAT = ["hour", "dow", "month"]
NUM = [f for f in B_FEATS if f not in CAT]

def folds():
    for q in range(4, 0, -1):
        q_start = TEST_START - pd.Timedelta(days=91 * q)
        q_end = q_start + pd.Timedelta(days=91)
        yield (f"Q-{q}", S[S.index < q_start - pd.Timedelta(days=H_MAX)],
               S[(S.index >= q_start) & (S.index < q_end)])
    yield ("TEST", S[S.index < TEST_START - pd.Timedelta(days=H_MAX)], S[S.index >= TEST_START])

def regret(part, pred, k=4):
    d = part[["price", "hour", "local_date", "h"]].assign(pred=pred)
    out = []
    for _, g in d.groupby(["local_date", "h"]):
        if len(g) < 20: continue
        out.append(g.nsmallest(k, "pred")["price"].mean() - g.nsmallest(k, "price")["price"].mean())
    return float(np.mean(out))

def score(part, pred_rel):
    pred = part["level"].values + pred_rel
    return dict(MAE=float(np.mean(np.abs(part["price"].values - pred))), regret=regret(part, pred))

# ---------------- model factories: fit(train) -> predict(test) returning y_rel predictions
def ridge(tr, te):
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    m = make_pipeline(pre, Ridge(alpha=1.0)).fit(tr[B_FEATS], tr["y_rel"])
    return m.predict(te[B_FEATS])

BASE_LGB = dict(objective="l1", learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)

def lgbm(params, rounds):
    def f(tr, te):
        m = lgb.train(params, lgb.Dataset(tr[B_FEATS], tr["y_rel"]), rounds)
        return m.predict(te[B_FEATS])
    return f

def mlp(tr, te, seed=0):
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    net = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3, learning_rate_init=1e-3,
                       batch_size=1024, max_iter=40, early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=6, random_state=seed)
    m = make_pipeline(pre, net)
    ys = tr["y_rel"].std()
    m.fit(tr[B_FEATS], tr["y_rel"] / ys)
    return m.predict(te[B_FEATS]) * ys

# ---------------- Optuna tuning of LightGBM on the 4 walk-forward folds (test set untouched)
cv_folds = [f for f in folds() if f[0] != "TEST"]

def objective(trial):
    p = dict(BASE_LGB,
             learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
             num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
             min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
             feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
             lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 10, log=True))
    rounds = trial.suggest_int("rounds", 100, 600, log=True)
    maes = [score(te, lgbm(p, rounds)(tr, te))["MAE"] for _, tr, te in cv_folds]
    print(f"  trial {trial.number}: {np.mean(maes):.2f}", flush=True)
    return float(np.mean(maes))

t0 = time.time()
if os.environ.get("SKIP_TUNING") and os.path.exists(OUT + "comparison.json"):
    prev = json.load(open(OUT + "comparison.json"))
    TUNED, best_rounds = prev["tuned_params"], prev["tuned_rounds"]
    trials_out, best_value, default_value = prev["optuna_trials"], None, None
else:
    prev = None
study = None if prev else optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
if study is not None:
    study.enqueue_trial(dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                             lambda_l2=1.0, rounds=233))   # current model as trial 0
    study.optimize(objective, n_trials=N_TRIALS)
    bp = dict(study.best_params); best_rounds = bp.pop("rounds")
    TUNED = dict(BASE_LGB, **bp)
    trials_out = [dict(number=t.number, value=t.value, **t.params) for t in study.trials]
    print(f"Optuna: {N_TRIALS} trials in {time.time() - t0:.0f}s, best walk-forward MAE {study.best_value:.2f}, "
          f"default {study.trials[0].value:.2f}\n  best params {bp}, rounds {best_rounds}")

# ---------------- run all models on all folds
results, preds_test, all_preds = {}, {}, []
for name, tr, te in folds():
    t1 = time.time()
    p = {"Linear (ridge)": ridge(tr, te),
         "LightGBM (default)": lgbm(BASE_LGB, 233)(tr, te),
         "LightGBM (tuned)": lgbm(TUNED, best_rounds)(tr, te),
         "Neural net (MLP)": mlp(tr, te, 0)}
    p["Ensemble (tuned LGBM + MLP)"] = (p["LightGBM (tuned)"] + p["Neural net (MLP)"]) / 2
    for m, v in p.items():
        results.setdefault(m, {})[name] = score(te, v)
    if name == "TEST":
        preds_test = p
    fold_df = te[["price", "h", "local_date"]].copy()
    fold_df["fold"] = name
    for m, v in p.items():
        fold_df[m] = te["level"].values + v
    all_preds.append(fold_df)
    print(name, f"{time.time() - t1:.0f}s", flush=True); print(name, f"{time.time() - t1:.0f}s", {m: round(r[name]["MAE"], 1) for m, r in results.items()})

summary = {m: dict(walk_forward_MAE=float(np.mean([r[f]["MAE"] for f in r if f != "TEST"])),
                   walk_forward_regret=float(np.mean([r[f]["regret"] for f in r if f != "TEST"])),
                   test_MAE=r["TEST"]["MAE"], test_regret=r["TEST"]["regret"], folds=r)
           for m, r in results.items()}
print(pd.DataFrame({m: {k: v for k, v in s.items() if k != "folds"} for m, s in summary.items()}).T.round(2))
pd.concat(all_preds).round(2).to_csv(OUT + "model_predictions.csv")
json.dump(dict(summary=summary, tuned_params=TUNED, tuned_rounds=best_rounds, optuna_trials=trials_out,
               conclusion=(prev or {}).get("conclusion", "")),
          open(OUT + "comparison.json", "w"), indent=2, default=str)
print("saved")
