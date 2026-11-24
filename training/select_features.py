"""Feature selection experiments (walk-forward, same folds as compare.py).
1) Linear: Ridge vs Lasso vs Elastic Net (penalty tuned on walk-forward MAE), Lasso sparsity.
2) LightGBM: SHAP-ranked backward selection (ranking from data before the first fold -> no leakage).
"""
import json, time, warnings
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from dataset import *
warnings.filterwarnings("ignore")

CAT = ["hour", "dow", "month"]
NUM = [f for f in B_FEATS if f not in CAT]
comp = json.load(open(OUT + "comparison.json"))
TUNED, ROUNDS = comp["tuned_params"], comp["tuned_rounds"]
TUNED = dict(TUNED, num_threads=4)


def folds():
    for q in range(4, 0, -1):
        qs = TEST_START - pd.Timedelta(days=91 * q)
        yield f"Q-{q}", S[S.index < qs - pd.Timedelta(days=H_MAX)], S[(S.index >= qs) & (S.index < qs + pd.Timedelta(days=91))]
    yield "TEST", S[S.index < TEST_START - pd.Timedelta(days=H_MAX)], S[S.index >= TEST_START]


FOLDS = list(folds())


def mae(te, pred_rel):
    return float(np.mean(np.abs(te["price"].values - (te["level"].values + pred_rel))))


def evaluate(fit_predict):
    r = {name: mae(te, fit_predict(tr, te)) for name, tr, te in FOLDS}
    return dict(wf=float(np.mean([v for k, v in r.items() if k != "TEST"])), test=r["TEST"], folds=r)


def linear(model, feats=B_FEATS):
    num, cat = [f for f in feats if f not in CAT], [f for f in feats if f in CAT]
    def fp(tr, te):
        pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        m = make_pipeline(pre, model).fit(tr[feats], tr["y_rel"])
        return m.predict(te[feats])
    return fp


out = {"linear": {}, "lgbm": {}}
t0 = time.time()
# ---------- 1) linear models, penalty grid
grids = {"Ridge": [0.1, 1, 10, 100, 1000],
         "Lasso": [0.01, 0.03, 0.1, 0.3, 1.0],
         "Elastic Net": [0.01, 0.03, 0.1, 0.3, 1.0]}
for name, alphas in grids.items():
    best = None
    for a in alphas:
        mdl = (Ridge(alpha=a) if name == "Ridge" else
               Lasso(alpha=a, max_iter=5000) if name == "Lasso" else ElasticNet(alpha=a, l1_ratio=0.5, max_iter=5000))
        r = evaluate(linear(mdl))
        print(f"{name:12s} alpha={a:<6} wf={r['wf']:.2f} test={r['test']:.2f}", flush=True)
        if best is None or r["wf"] < best["wf"]:
            best = dict(r, alpha=a)
    out["linear"][name] = best

# Lasso sparsity at the chosen alpha, fitted on all pre-test data
_, tr, _ = FOLDS[-1]
a = out["linear"]["Lasso"]["alpha"]
pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
pipe = make_pipeline(pre, Lasso(alpha=a, max_iter=5000)).fit(tr[B_FEATS], tr["y_rel"])
names = list(pipe[0].get_feature_names_out()); coef = pipe[-1].coef_
num_coef = {n.replace("num__", ""): float(c) for n, c in zip(names, coef) if n.startswith("num__")}
cat_nonzero = {f: int(sum(1 for n, c in zip(names, coef) if n.startswith(f"cat__{f}_") and abs(c) > 1e-9)) for f in CAT}
dropped = [f for f, c in num_coef.items() if abs(c) < 1e-9] + [f for f, n in cat_nonzero.items() if n == 0]
out["lasso_coefs"] = dict(numeric=num_coef, categorical_levels_kept=cat_nonzero, dropped=dropped,
                          kept=len(B_FEATS) - len(dropped), total=len(B_FEATS))
print(f"Lasso keeps {len(B_FEATS) - len(dropped)}/{len(B_FEATS)} features; dropped: {dropped}  ({time.time() - t0:.0f}s)", flush=True)

# ---------- 2) LightGBM SHAP-ranked selection
_, rank_tr, _ = FOLDS[0]          # data before the first walk-forward quarter
m = lgb.train(TUNED, lgb.Dataset(rank_tr[B_FEATS], rank_tr["y_rel"]), ROUNDS)
sub = rank_tr.sample(min(40000, len(rank_tr)), random_state=0)
imp = pd.Series(np.abs(m.predict(sub[B_FEATS], pred_contrib=True)[:, :-1]).mean(0), index=B_FEATS).sort_values(ascending=False)
out["shap_rank"] = imp.round(3).to_dict()
print("SHAP rank:", list(imp.index), flush=True)
for k in [24, 20, 16, 12, 8, 5]:
    feats = list(imp.index[:k])
    def fp(tr, te, feats=feats):
        mm = lgb.train(TUNED, lgb.Dataset(tr[feats], tr["y_rel"]), ROUNDS)
        return mm.predict(te[feats])
    r = evaluate(fp)
    out["lgbm"][str(k)] = dict(r, features=feats)
    print(f"LightGBM top-{k:2d}: wf={r['wf']:.2f} test={r['test']:.2f}  ({time.time() - t0:.0f}s)", flush=True)

json.dump(out, open(OUT + "feature_selection.json", "w"), indent=2)
print("saved")
