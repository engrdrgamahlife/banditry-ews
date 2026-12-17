"""Core functions for the ESTML banditry pipeline.

Unit of analysis: LGA-month. Every feature for month t is built only from
information available at the end of month t-1, so there is no target leakage.
"""
import re
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats
from scipy.sparse import csr_matrix, diags

import config as C

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ----------------------------------------------------------------------------
# 1. Data loading and the banditry label
# ----------------------------------------------------------------------------
def load_boundaries():
    g = gpd.read_file(C.LGA_BOUNDARIES)
    g = g[[C.LGA_ID, C.LGA_NAME, C.STATE_NAME, "geometry"]].copy()
    g = g.to_crs(4326).reset_index(drop=True)
    gm = g.to_crs("EPSG:32632")  # UTM 32N covers Nigeria; metres
    g["area_km2"] = gm.area / 1e6
    cent = gm.centroid.to_crs(4326)
    g["lat"], g["lon"] = cent.y.values, cent.x.values
    border = gm.dissolve().boundary.iloc[0]
    g["dist_border_km"] = gm.centroid.distance(border).values / 1000
    return g


def _rx(pattern):
    return re.compile(pattern, re.IGNORECASE)


def label_banditry(acled: pd.DataFrame):
    """Apply the transparent rule set in config.py. Returns (events, steps, excluded_uag)."""
    a = acled.copy()
    a["event_date"] = pd.to_datetime(a["event_date"], errors="coerce")
    for col in ["actor1", "actor2", "assoc_actor_1", "assoc_actor_2", "notes", "sub_event_type", "event_type"]:
        if col not in a.columns:
            a[col] = ""
        a[col] = a[col].fillna("").astype(str)
    a["fatalities"] = pd.to_numeric(a.get("fatalities", 0), errors="coerce").fillna(0)
    actors = a["actor1"] + " | " + a["actor2"] + " | " + a["assoc_actor_1"] + " | " + a["assoc_actor_2"]

    steps = [("ACLED events for Nigeria (raw file)", len(a))]
    a = a[(a["event_date"] >= C.START) & (a["event_date"] <= C.END)]
    actors = actors.loc[a.index]
    steps.append(("Within 2013 to 2023", len(a)))

    keep_type = a["event_type"].isin(C.KEEP_EVENT_TYPES) & (
        (a["event_type"] != "Strategic developments") | a["sub_event_type"].isin(C.KEEP_STRATEGIC_SUBTYPES))
    a, actors = a[keep_type], actors[keep_type]
    steps.append(("Violent event types kept (protests, riots, remote violence removed)", len(a)))

    insurg = actors.str.contains(_rx(C.INSURGENT_ACTORS))
    a, actors = a[~insurg], actors[~insurg]
    steps.append(("Jihadist actors removed (JAS, ISWAP, Ansaru, Lakurawa)", len(a)))

    state_init = a["actor1"].str.contains(_rx(C.STATE_FORCES))
    a, actors = a[~state_init], actors[~state_init]
    steps.append(("Events initiated by state forces removed", len(a)))

    bandit = (actors.str.contains(_rx(C.BANDIT_ACTORS)) | a["notes"].str.contains(_rx(C.BANDIT_NOTES))
              | (actors.str.contains(_rx(C.UAG_ACTOR)) & a["notes"].str.contains(_rx(C.UAG_NOTES))))
    excluded_uag = a[~bandit & actors.str.contains(_rx(C.UAG_ACTOR))]
    a = a[bandit]
    steps.append(("Banditry rule satisfied (actor or event notes)", len(a)))
    return a, steps, excluded_uag


def assign_lga(events: pd.DataFrame, lga: gpd.GeoDataFrame):
    pts = gpd.GeoDataFrame(events, geometry=gpd.points_from_xy(events["longitude"], events["latitude"]), crs=4326)
    j = gpd.sjoin(pts, lga[[C.LGA_ID, C.STATE_NAME, "geometry"]], how="inner", predicate="within")
    j = j[~j.index.duplicated()]
    return pd.DataFrame(j.drop(columns=["geometry", "index_right"]))


def validation_sample(events, excluded_uag, n_in=200, n_out=100):
    cols = [c for c in ["event_id_cnty", "event_date", "event_type", "sub_event_type", "actor1", "actor2",
                        "admin1", "admin2", "notes"] if c in events.columns]
    s1 = events.sample(min(n_in, len(events)), random_state=C.RANDOM_STATE)[cols].assign(in_label=1)
    s2 = excluded_uag.sample(min(n_out, len(excluded_uag)), random_state=C.RANDOM_STATE)[cols].assign(in_label=0)
    out = pd.concat([s1, s2]).sample(frac=1, random_state=C.RANDOM_STATE)
    out["is_banditry"] = ""  # code 1 or 0 by hand
    return out


def label_quality(coded: pd.DataFrame):
    coded = coded.copy()
    if "is_banditry_coder1" in coded and ("is_banditry" not in coded or coded["is_banditry"].isna().all()):
        coded["is_banditry"] = coded["is_banditry_coder1"]      # no consensus column yet: use coder 1
    if "is_banditry" not in coded: return None
    c = coded.dropna(subset=["is_banditry"])
    c["is_banditry"] = pd.to_numeric(c["is_banditry"], errors="coerce")
    c = c[c["is_banditry"].isin([0, 1])]
    if c.empty:
        return None
    c["is_banditry"] = c["is_banditry"].astype(int)
    inc = c[c.in_label == 1]
    exc = c[c.in_label == 0]
    precision = inc["is_banditry"].mean() if len(inc) else np.nan
    missed = exc["is_banditry"].mean() if len(exc) else np.nan
    def wilson(k, n, z=1.96):
        if n == 0: return (np.nan, np.nan)
        p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return ((c - h) / d, (c + h) / d)
    out = {"precision": precision, "n_coded_in": len(inc), "missed_share": missed, "n_coded_out": len(exc),
           "precision_ci": wilson(int(inc["is_banditry"].sum()), len(inc))}
    # agreement between two independent coders, if a second coder's column is present
    if "is_banditry_coder2" in c:
        c = c.assign(is_banditry_coder2=pd.to_numeric(c["is_banditry_coder2"], errors="coerce"))
        b2 = c[c["is_banditry_coder2"].isin([0, 1])]
        if len(b2) >= 20:
            from sklearn.metrics import cohen_kappa_score
            if "is_banditry_coder1" not in b2: return out
            b2 = b2.assign(is_banditry_coder1=pd.to_numeric(b2["is_banditry_coder1"], errors="coerce"))
            b2 = b2[b2["is_banditry_coder1"].isin([0, 1])]
            a1 = b2["is_banditry_coder1"].astype(float).astype(int)
            out["kappa"] = cohen_kappa_score(a1, b2["is_banditry_coder2"].astype(float).astype(int)); out["n_double"] = len(b2)
            out["raw_agree"] = float((a1.values == b2["is_banditry_coder2"].astype(float).astype(int).values).mean())
    return out


# ----------------------------------------------------------------------------
# 2. LGA-month panel and leakage-free features
# ----------------------------------------------------------------------------
def queen_weights(lga):
    from libpysal.weights import Queen
    w = Queen.from_dataframe(lga, use_index=True, silence_warnings=True)
    n = len(lga)
    rows, cols = [], []
    for i, nb in w.neighbors.items():
        for j in nb:
            rows.append(i); cols.append(j)
    W = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    deg = np.asarray(W.sum(1)).ravel()
    deg[deg == 0] = 1
    return diags(1 / deg) @ W, w


def build_panel(ev, lga, W, covariates=None, state_ind=None, extra_months=0):
    """extra_months > 0 adds empty future months so that features for the next forecast origin exist."""
    months = pd.period_range(C.START, C.END, freq="M")
    if extra_months:
        months = pd.period_range(C.START, months[-1] + extra_months, freq="M")
    L, T = len(lga), len(months)
    idx = {p: i for i, p in enumerate(lga[C.LGA_ID])}
    ev = ev.copy()
    ev["m"] = ev["event_date"].dt.to_period("M")
    mi = {m: t for t, m in enumerate(months)}
    Y = np.zeros((L, T)); F = np.zeros((L, T))
    for (p, m), g in ev.groupby([C.LGA_ID, "m"]):
        if p in idx and m in mi:
            Y[idx[p], mi[m]] = len(g)
            F[idx[p], mi[m]] = g["fatalities"].sum()

    state_codes = pd.factorize(lga[C.STATE_NAME])[0]
    S = csr_matrix((np.ones(L), (state_codes, np.arange(L))))  # state x LGA

    feats = {}
    def lag(A, k):
        out = np.full_like(A, np.nan); out[:, k:] = A[:, :-k]; return out
    def roll(A, k):  # mean of months t-k .. t-1
        c = np.cumsum(np.pad(A, ((0, 0), (1, 0))), axis=1)
        out = np.full_like(A, np.nan)
        out[:, k:] = (c[:, k:-1] - c[:, :-k - 1]) / k
        return out
    for k in (1, 2, 3, 12):
        feats[f"lag{k}"] = lag(Y, k)
    for k in (3, 6, 12):
        feats[f"roll{k}"] = roll(Y, k)
    feats["fatal_roll3"] = roll(F, 3)
    hist = np.cumsum(Y, axis=1) / np.arange(1, T + 1)
    feats["hist_mean"] = lag(hist, 1)
    since = np.zeros_like(Y); last = np.full(L, -1)
    for t in range(T):
        since[:, t] = np.where(last >= 0, t - last, t + 24)
        last = np.where(Y[:, t] > 0, t, last)
    feats["months_since_event"] = np.minimum(since, 60)
    feats["nb_lag1"] = np.vstack([W @ np.nan_to_num(feats["lag1"][:, t]) for t in range(T)]).T
    feats["nb_roll3"] = np.vstack([W @ np.nan_to_num(feats["roll3"][:, t]) for t in range(T)]).T
    st_tot = np.vstack([S.T @ (S @ np.nan_to_num(feats["roll3"][:, t])) for t in range(T)]).T
    feats["state_roll3_excl"] = st_tot - np.nan_to_num(feats["roll3"])

    rows = []
    for name, A in feats.items():
        rows.append(A.ravel())
    X = pd.DataFrame(np.column_stack(rows), columns=list(feats))
    X[C.LGA_ID] = np.repeat(lga[C.LGA_ID].values, T)
    X["state"] = np.repeat(lga[C.STATE_NAME].values, T)
    X["period"] = np.tile(months, L)
    X["y"] = Y.ravel()
    X["fatalities"] = F.ravel()
    moy = X["period"].dt.month
    X["month_sin"], X["month_cos"] = np.sin(2 * np.pi * moy / 12), np.cos(2 * np.pi * moy / 12)
    X["dry_season"] = moy.isin(C.DRY_MONTHS).astype(int)
    static = lga.set_index(C.LGA_ID)[["area_km2", "lat", "lon", "dist_border_km"]]
    static["log_area"] = np.log(static.pop("area_km2"))
    X = X.join(static, on=C.LGA_ID)
    static_cols = ["log_area", "lat", "lon", "dist_border_km"]
    if covariates is not None:
        cov = covariates.set_index(C.LGA_ID).select_dtypes("number")
        for c in cov.columns:
            if "pop" in c.lower():
                cov[c] = np.log1p(cov[c]); cov = cov.rename(columns={c: "log_" + c})
        X = X.join(cov, on=C.LGA_ID); static_cols += list(cov.columns)
    if state_ind is not None:
        si = state_ind.set_index(C.STATE_NAME).select_dtypes("number").add_prefix("state_")
        X = X.join(si, on="state"); static_cols += list(si.columns)
    X = X[X["period"] >= months[12]].reset_index(drop=True)  # need 12 months of history
    groups = {
        "temporal": ["lag1", "lag2", "lag3", "lag12", "roll3", "roll6", "roll12", "fatal_roll3", "hist_mean", "months_since_event"],
        "spatial": ["nb_lag1", "nb_roll3", "state_roll3_excl"],
        "seasonal": ["month_sin", "month_cos", "dry_season"],
        "static": static_cols,
    }
    return X, groups, Y, months


# ----------------------------------------------------------------------------
# 3. Models and metrics
# ----------------------------------------------------------------------------
def poisson_deviance(y, mu):
    mu = np.clip(mu, 1e-9, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(np.mean(2 * (t - (y - mu))))


def metrics(y, mu):
    from sklearn.metrics import r2_score
    return {"MAE": float(np.mean(np.abs(y - mu))), "RMSE": float(np.sqrt(np.mean((y - mu) ** 2))),
            "Deviance": poisson_deviance(y, mu), "R2": float(r2_score(y, mu))}


def baseline_preds(df, train):
    hm = train.groupby(C.LGA_ID)["y"].mean()
    return {
        "Historical mean": df[C.LGA_ID].map(hm).fillna(0).values,
        "Persistence": df["lag1"].values,
        "Seasonal naive": df["lag12"].values,
        "3-month mean": df["roll3"].values,
    }


def fit_xgb(Xtr, ytr, Xva=None, yva=None, params=None, n_estimators=None):
    import xgboost as xgb
    p = dict(objective="count:poisson", tree_method="hist", learning_rate=0.05, subsample=0.8,
             colsample_bytree=0.8, max_depth=4, min_child_weight=5, reg_lambda=1.0,
             random_state=C.RANDOM_STATE, n_jobs=-1, max_delta_step=0.7)
    p.update(params or {})
    if Xva is not None:
        m = xgb.XGBRegressor(n_estimators=2000, early_stopping_rounds=50, eval_metric="poisson-nloglik", **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return m, m.best_iteration + 1
    m = xgb.XGBRegressor(n_estimators=n_estimators or 400, **p)
    m.fit(Xtr, ytr, verbose=False)
    return m, n_estimators


def fit_rf(Xtr, ytr, params):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=C.RANDOM_STATE, max_features=0.5, **params)
    return m.fit(Xtr.fillna(0), ytr)


def fit_glm(Xtr, ytr, alpha):
    from sklearn.linear_model import PoissonRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, FunctionTransformer
    m = make_pipeline(FunctionTransformer(lambda Z: np.sign(Z) * np.log1p(np.abs(Z))), StandardScaler(),
                      PoissonRegressor(alpha=alpha, max_iter=1000))
    return m.fit(Xtr.fillna(0), ytr)


def tune_and_fit(train, valid, test, feats):
    """Tune on the validation year, refit on train+valid, predict the test years."""
    Xtr, ytr, Xva, yva = train[feats], train.y, valid[feats], valid.y
    best = {}
    # XGBoost
    grid = [dict(max_depth=d, min_child_weight=w) for d in (3, 5) for w in (1, 5)]
    res = []
    for g in grid:
        m, n = fit_xgb(Xtr, ytr, Xva, yva, g)
        res.append((poisson_deviance(yva.values, m.predict(Xva)), g, n))
    dev, g, n = min(res, key=lambda r: r[0]); best["XGBoost"] = (g, n)
    # Random forest
    res = []
    for g in (dict(max_depth=None, min_samples_leaf=20), dict(max_depth=12, min_samples_leaf=5)):
        m = fit_rf(Xtr, ytr, g)
        res.append((poisson_deviance(yva.values, m.predict(Xva.fillna(0))), g))
    best["Random forest"] = min(res, key=lambda r: r[0])[1]
    # Poisson GLM
    res = []
    for a in (1e-4, 1e-2, 1.0):
        m = fit_glm(Xtr, ytr, a)
        res.append((poisson_deviance(yva.values, m.predict(Xva.fillna(0))), a))
    best["Poisson GLM"] = min(res, key=lambda r: r[0])[1]

    full = pd.concat([train, valid])
    g, n = best["XGBoost"]
    models = {
        "Poisson GLM": fit_glm(full[feats], full.y, best["Poisson GLM"]),
        "Random forest": fit_rf(full[feats], full.y, best["Random forest"]),
        "XGBoost": fit_xgb(full[feats], full.y, params=g, n_estimators=int(n * 1.1))[0],
    }
    preds = {k: np.clip(m.predict(test[feats] if k == "XGBoost" else test[feats].fillna(0)), 0, None)
             for k, m in models.items()}
    return models, preds, best


def rolling_cv(panel, feats, best):
    """Expanding-window folds on the pre-test years; returns per-model fold scores."""
    out = {}
    g, n = best["XGBoost"]
    for yr in C.CV_YEARS:
        tr = panel[panel.period.dt.year < yr]; te = panel[panel.period.dt.year == yr]
        pr = baseline_preds(te, tr)
        pr["Poisson GLM"] = fit_glm(tr[feats], tr.y, best["Poisson GLM"]).predict(te[feats].fillna(0))
        pr["Random forest"] = fit_rf(tr[feats], tr.y, best["Random forest"]).predict(te[feats].fillna(0))
        pr["XGBoost"] = fit_xgb(tr[feats], tr.y, params=g, n_estimators=n)[0].predict(te[feats])
        pr.update(fit_extra_count_models(tr, te, feats)[0])
        for k, mu in pr.items():
            out.setdefault(k, []).append(metrics(te.y.values, np.clip(mu, 0, None)))
    return out


def cluster_bootstrap_mae_diff(test, mu_a, mu_b, reps=1000):
    """95% CI for MAE(a) - MAE(b), resampling whole LGAs."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    d = pd.DataFrame({"g": test[C.LGA_ID].values, "ea": np.abs(test.y.values - mu_a), "eb": np.abs(test.y.values - mu_b)})
    agg = d.groupby("g")[["ea", "eb"]].agg(["sum", "count"])
    sa, sb, cnt = agg[("ea", "sum")].values, agg[("eb", "sum")].values, agg[("ea", "count")].values
    diffs = []
    for _ in range(reps):
        i = rng.integers(0, len(sa), len(sa))
        diffs.append(sa[i].sum() / cnt[i].sum() - sb[i].sum() / cnt[i].sum())
    return np.percentile(diffs, [2.5, 97.5])


def cluster_bootstrap_dev_diff(test, mu_a, mu_b, reps=1000):
    """95% CI for mean Poisson deviance(a) - deviance(b), resampling whole LGAs."""
    y = test.y.values
    def dev(mu):
        mu = np.clip(mu, 1e-9, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(y > 0, y * np.log(y / mu), 0.0)
        return 2 * (t - (y - mu))
    rng = np.random.default_rng(C.RANDOM_STATE)
    d = pd.DataFrame({"g": test[C.LGA_ID].values, "a": dev(mu_a), "b": dev(mu_b)})
    agg = d.groupby("g")[["a", "b"]].agg(["sum", "count"])
    sa, sb, cnt = agg[("a", "sum")].values, agg[("b", "sum")].values, agg[("a", "count")].values
    out = []
    for _ in range(reps):
        i = rng.integers(0, len(sa), len(sa))
        out.append((sa[i].sum() - sb[i].sum()) / cnt[i].sum())
    return np.percentile(out, [2.5, 97.5])


def hotspot_scores(test, mu, lga, k):
    d = test[[C.LGA_ID, "y"]].assign(mu=mu, yr=test.period.dt.year)
    area = lga.set_index(C.LGA_ID)["area_km2"]
    out = []
    for yr, g in d.groupby("yr"):
        a = g.groupby(C.LGA_ID)[["y", "mu"]].sum()
        top_pred = a.mu.nlargest(k).index; top_obs = a.y.nlargest(k).index
        p_at_k = len(set(top_pred) & set(top_obs)) / k
        hit = a.loc[top_pred, "y"].sum() / max(a.y.sum(), 1)
        area_share = area.loc[top_pred].sum() / area.sum()
        rho = stats.spearmanr(a.y, a.mu).correlation
        out.append({"year": yr, "precision_at_k": p_at_k, "PAI": hit / area_share, "hit_rate": hit, "spearman": rho})
    return pd.DataFrame(out)


def surge_thresholds(train):
    q = train.groupby(C.LGA_ID)["y"].quantile(0.9)
    return np.maximum(1, np.ceil(q))


def surge_prob(mu, thr):
    return 1 - stats.poisson.cdf(thr - 1, np.clip(mu, 1e-9, None))


def _glm_design(X):
    """Same signed-log transform as the Poisson GLM, then standardised with training statistics."""
    Z = np.sign(X) * np.log1p(np.abs(X))
    return Z


import warnings
warnings.filterwarnings("ignore", module="statsmodels")


class NegBinGLM:
    """NB2 negative binomial regression (statsmodels), dispersion estimated by maximum likelihood."""
    def fit(self, X, y):
        import statsmodels.api as sm
        Z = _glm_design(X.fillna(0).values.astype(float))
        self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-9
        Zs = sm.add_constant((Z - self.mu_) / self.sd_, has_constant="add")
        start = None
        try:
            from sklearn.linear_model import PoissonRegressor
            pr = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(Zs[:, 1:], y)
            start = np.r_[pr.intercept_, pr.coef_, 1.0]
        except Exception:
            pass
        self.res_ = sm.NegativeBinomial(np.asarray(y, float), Zs, loglike_method="nb2").fit(
            start_params=start, method="bfgs", maxiter=300, disp=0)
        self.alpha_ = float(self.res_.params[-1])
        return self

    def predict(self, X):
        import statsmodels.api as sm
        Z = (_glm_design(X.fillna(0).values.astype(float)) - self.mu_) / self.sd_
        b = self.res_.params[:-1]
        return np.exp(np.clip(sm.add_constant(Z, has_constant="add") @ b, -30, 30))


class HurdlePoisson:
    """Hurdle model: logistic regression for any event, shifted Poisson regression (y - 1) for the size of positive months."""
    def __init__(self, alpha=1e-4):
        self.alpha = alpha

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression, PoissonRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler, FunctionTransformer
        tf = lambda: FunctionTransformer(lambda Z: np.sign(Z) * np.log1p(np.abs(Z)))
        X = X.fillna(0); y = np.asarray(y)
        self.zero_ = make_pipeline(tf(), StandardScaler(), LogisticRegression(C=1.0 / max(self.alpha, 1e-6), max_iter=2000)).fit(X, (y > 0).astype(int))
        pos = y > 0
        self.size_ = make_pipeline(tf(), StandardScaler(), PoissonRegressor(alpha=self.alpha, max_iter=1000)).fit(X[pos], y[pos] - 1)
        return self

    def predict(self, X):
        X = X.fillna(0)
        return self.zero_.predict_proba(X)[:, 1] * (1 + self.size_.predict(X))


def fit_extra_count_models(full, test, feats):
    """Stronger statistical baselines for sparse, overdispersed counts."""
    out, info = {}, {}
    nb = NegBinGLM().fit(full[feats], full.y)
    out["Negative binomial GLM"] = np.clip(nb.predict(test[feats]), 0, None); info["nb_alpha"] = nb.alpha_
    hp = HurdlePoisson().fit(full[feats], full.y)
    out["Hurdle (logit + Poisson)"] = np.clip(hp.predict(test[feats]), 0, None)
    return out, info
