"""Builds the JSON payload that feeds the phone-style frontend (frontend/app.html)."""
import json, math
import numpy as np, pandas as pd
from core import TZ, MODELS, FRIENDLY
import track

PROFILES = {
    "ev": dict(label="Electric car", icon="car", kwh_year=2700, session_kwh=30, power_kw=7.4),
    "boiler": dict(label="Heat-pump boiler", icon="flame", kwh_year=1500, session_kwh=4, power_kw=2.0),
    "home": dict(label="Wash, dry & dishes", icon="wash-machine", kwh_year=700, session_kwh=1.5, power_kw=1.5),
}
STRATS = ["No planning (18:00)", "Same hours every week", "Follow the app", "Perfect hindsight"]
ARENA_MODELS = ["LightGBM (tuned)", "LightGBM (default)", "Linear (ridge)", "Neural net (MLP)",
                "Ensemble (tuned LGBM + MLP)"]


def _r(x, n=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def _csv(name):
    df = pd.read_csv(MODELS / name, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    return df


def week_block(fc, prices, wx, live):
    X = fc.predict(fc.build(prices, wx))
    last_known = X.attrs["last_known"]
    p_loc = prices.copy(); p_loc.index = p_loc.index.tz_convert(TZ)
    now = pd.Timestamp.now(tz=TZ).floor("h") if live else last_known.tz_localize(TZ)
    pub = p_loc[(p_loc.index >= now.normalize()) & (p_loc.index < last_known.tz_localize(TZ) + pd.Timedelta(days=1))]
    f = X.copy(); f.index = f.index.tz_convert(TZ)
    rows = [dict(t=t.isoformat(), m=_r(v), lo=None, hi=None, k="p") for t, v in pub.items()]
    rows += [dict(t=t.isoformat(), m=_r(r.pred), lo=_r(r.p10), hi=_r(r.p90), k="f") for t, r in f.iterrows()]
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["t"]):
        if r["t"] not in seen:
            seen.add(r["t"]); out.append(r)
    return X, last_known, now, out


def whatif_block(fc, X):
    winds, temps = [-80, -60, -40, -20, 0, 20, 40, 60, 80, 100], [-10, -5, 0, 5, 10]
    out = {"wind": winds, "temp": temps, "days": []}
    frames = []
    for w in winds:
        for t in temps:
            Xs = X.copy()
            Xs["wind_onshore"] *= 1 + w / 100; Xs["wind_offshore"] *= 1 + w / 100
            Xs["wind_offshore_cubed"] = np.clip(Xs["wind_offshore"], 0, 45) ** 3 / 1e4
            Xs["temp"] += t; Xs["heating_degrees"] = np.clip(15 - Xs["temp"], 0, None)
            Xs["_key"] = f"{w}|{t}"
            frames.append(Xs)
    big = pd.concat(frames)
    big["pred"] = fc.predict(big.drop(columns="_key"))["pred"].values
    for d in sorted(X["local_date"].unique()):
        sel = big[big["local_date"] == d]
        if len(sel) < 20 * len(frames):
            continue
        grid = {k: [_r(v) for v in g["pred"]] for k, g in sel.groupby("_key")}
        hrs = [int(h) for h in X[X["local_date"] == d].index.tz_convert(TZ).hour]
        out["days"].append(dict(date=pd.Timestamp(d).strftime("%Y-%m-%d"), hours=hrs, grid=grid))
    return out


def savings_block(bt):
    price = bt["price"][~bt.index.duplicated()]
    d = bt.copy()
    d["origin"] = pd.to_datetime(d["local_date"]) - pd.to_timedelta(d["h"], unit="D")
    res = {}
    for key, pr in PROFILES.items():
        k = max(1, math.ceil(pr["session_kwh"] / pr["power_kw"]))
        res[key] = {}
        for flex in (1, 2, 3):
            rows = []
            for L, g in d[d["h"] <= flex].groupby("origin"):
                if len(g) < 20 * flex:
                    continue
                g = g[~g.index.duplicated()]
                ev = pd.Timestamp(L + pd.Timedelta(days=1, hours=18)).tz_localize(TZ)
                plug = price.reindex(pd.date_range(ev, periods=k, freq="1h")).mean()
                if np.isnan(plug):
                    continue
                rows.append([plug, g.nsmallest(k, "base_4w")["price"].mean(), g.nsmallest(k, "pred")["price"].mean(),
                             g.nsmallest(k, "price")["price"].mean()])
            m = np.array(rows).mean(axis=0) * pr["kwh_year"] / 1000
            res[key][str(flex)] = dict(zip(STRATS, [_r(v, 0) for v in m]), n=len(rows))
    return dict(profiles={k: {kk: vv for kk, vv in v.items()} for k, v in PROFILES.items()}, strategies=STRATS,
                results=res, start=bt.index.min().strftime("%b %Y"), end=bt.index.max().strftime("%b %Y"))


def game_block(bt, n=40, seed=7):
    price = bt["price"][~bt.index.duplicated()]
    h2 = bt[bt["h"] == 2]
    rounds = []
    for d, g in h2.groupby("local_date"):
        g = g[~g.index.duplicated()]
        if len(g) != 24:
            continue
        lw_idx = g.index - pd.Timedelta(days=7)
        lw = price.reindex(lw_idx)
        if lw.isna().any():
            continue
        rounds.append(dict(date=pd.Timestamp(d).strftime("%Y-%m-%d"),
                           label=pd.Timestamp(d).strftime("%A %d %B %Y"),
                           actual=[_r(v) for v in g["price"]], ai=[_r(v) for v in g["pred"]],
                           lastweek=[_r(v) for v in lw]))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rounds), size=min(n, len(rounds)), replace=False)
    return [rounds[i] for i in idx]


def lab_block(meta):
    comp = json.load(open(MODELS / "comparison.json"))
    s = comp["summary"]
    board = sorted([dict(name=m, wf=_r(v["walk_forward_MAE"], 2), test=_r(v["test_MAE"], 2),
                         wf_regret=_r(v["walk_forward_regret"], 2), test_regret=_r(v["test_regret"], 2))
                    for m, v in s.items()], key=lambda r: r["wf"])
    arena = None
    try:
        mp = _csv("model_predictions.csv")
        mp = mp[mp["h"] == 2]
        mp = mp[~mp.index.duplicated()].sort_index()
        arena = dict(t=[t.isoformat() for t in mp.index], actual=[_r(v) for v in mp["price"]],
                     fold=list(mp["fold"]), models=ARENA_MODELS,
                     preds={m: [_r(v) for v in mp[m]] for m in ARENA_MODELS if m in mp.columns})
    except FileNotFoundError:
        pass
    tp = _csv("test_predictions.csv")
    evo = []
    for d, g in tp.groupby("local_date"):
        g1 = g[g["h"] == 1]
        if len(g1) != 24 or any(len(g[g["h"] == h]) != 24 for h in range(1, 7)):
            continue
        evo.append(dict(date=pd.Timestamp(d).strftime("%Y-%m-%d"), label=pd.Timestamp(d).strftime("%a %d %b %Y"),
                        actual=[_r(v) for v in g1["price"]],
                        f={str(h): [_r(v) for v in g[g["h"] == h]["pred"]] for h in range(1, 7)}))
    res = meta["results"]
    horizon = {lab: [_r(v) for v in res[k]["MAE_by_h"].values()] for k, lab in
               [("Model (two-stage)", "Our model"), ("Same hour, last known day", "Same as last official day"),
                ("Same hour, last week", "Same as last week"), ("4-week hour-of-week average", "4-week average")]}
    shap = [dict(name=FRIENDLY.get(k, k), v=_r(v, 2)) for k, v in
            sorted(meta["shap_importance"].items(), key=lambda kv: -kv[1])[:10]]
    two = res["Model (two-stage)"]
    fs = None
    try:
        f = json.load(open(MODELS / "feature_selection.json"))
        fn = lambda k: FRIENDLY.get(k + "_rel", FRIENDLY.get(k, k)) if k not in FRIENDLY else FRIENDLY[k]
        fs = dict(linear=[dict(name=n, alpha=v["alpha"], wf=_r(v["wf"], 2), test=_r(v["test"], 2)) for n, v in f["linear"].items()],
                  lasso_kept=f["lasso_coefs"]["kept"], lasso_total=f["lasso_coefs"]["total"],
                  lasso_dropped=[fn(d) for d in f["lasso_coefs"]["dropped"]],
                  curve=[dict(k=int(k), wf=_r(v["wf"], 2), test=_r(v["test"], 2)) for k, v in sorted(f["lgbm"].items(), key=lambda kv: -int(kv[0]))],
                  rank=[dict(name=fn(k), v=_r(v, 2)) for k, v in f["shap_rank"].items()])
    except FileNotFoundError:
        pass
    return dict(board=board, conclusion=comp.get("conclusion", ""), trials=comp.get("optuna_trials", []), fs=fs,
                arena=arena, evolution=evo, horizon=horizon, shap=shap,
                metrics=dict(mae=_r(two["MAE"]), regret=_r(two["cheapest4_regret"]),
                             persist=_r(res["Same hour, last known day"]["MAE"]),
                             base=_r(res["4-week hour-of-week average"]["MAE"]),
                             base_regret=_r(res["4-week hour-of-week average"]["cheapest4_regret"]),
                             coverage=_r(meta["band_coverage"] * 100, 0), stageA=_r(meta["stageA_mae"], 0),
                             stageA_naive=_r(meta["stageA_mae_naive"], 0), test_start=meta["test_start"][:10]))


def static_blocks(bt, meta):
    """Parts that only depend on the trained model and backtest (computed once, then cached)."""
    return dict(savings=savings_block(bt), game=game_block(bt), lab=lab_block(meta))


def build(fc, prices, wx, mode, fetched, static):
    live = mode == "live"
    X, last_known, now, week = week_block(fc, prices, wx, live)
    return dict(
        meta=dict(live=live, mode=mode, last_known=last_known.strftime("%a %d %b"), updated=fetched.strftime("%d %b %H:%M"),
                  now=now.isoformat(), fixed=14.0),
        week=week, whatif=whatif_block(fc, X), live=track.summary(prices), **static)
