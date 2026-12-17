"""Run the full ESTML experiment and write every number, table and figure the manuscript needs.

    python run_all.py            # full run
    python run_all.py --fast     # quicker run for checking the set-up (fewer bootstrap reps)

Outputs (in outputs/):
    results.json        values, tables and sentences used by fill_manuscript.py
    figures/*.png       300 dpi figures
    tables/*.csv        all tables
    label_validation_sample.csv   300 events to code by hand (see README)
"""
import json
import sys
import time
import numpy as np
import pandas as pd

import config as C
import estml as E
import figures as FG

FAST = "--fast" in sys.argv
t0 = time.time()
(C.OUT / "figures").mkdir(parents=True, exist_ok=True)
(C.OUT / "tables").mkdir(parents=True, exist_ok=True)
V, TABLES, LOG = {}, {}, []


def say(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def f(x, d=2):
    return f"{x:,.{d}f}"


def table(name, df, title):
    df.to_csv(C.OUT / "tables" / f"{name}.csv", index=False)
    TABLES[name] = {"title": title, "header": list(map(str, df.columns)),
                    "rows": [[str(v) for v in r] for r in df.astype(object).values.tolist()]}


# --------------------------------------------------------------------------- data and label
say("Loading boundaries and Nigeria Watch data")
import ngw
lga = E.load_boundaries()
raw, skipped = ngw.load(C.NGW_DIR)
raw, match_rep, unmatched, fuzzy = ngw.match_lgas(raw, lga)
events, steps, excl_near = ngw.label(raw)
ev = events[events[C.LGA_ID].notna()].copy()
steps.append(("Matched to an LGA in the OCHA boundary file", len(ev)))
table("filter_steps", pd.DataFrame(steps, columns=["Step", "Events remaining"]).assign(
    **{"Events remaining": lambda d: d["Events remaining"].map("{:,}".format)}),
    "Construction of the banditry event set from Nigeria Watch")
V["N_RAW"] = f"{steps[0][1]:,}"; V["N_PERIOD"] = f"{steps[1][1]:,}"; V["N_BANDITRY"] = f"{len(ev):,}"
V["N_CANDIDATE"] = f"{steps[2][1]:,}"
V["N_JIHADIST_REMOVED"] = f"{steps[2][1] - steps[3][1]:,}"; V["N_SECURITY_REMOVED"] = f"{steps[3][1] - steps[4][1]:,}"
V["N_PRE_MATCH"] = f"{steps[4][1]:,}"; V["N_UNMATCHED"] = f"{steps[4][1] - len(ev):,}"; V["PCT_UNMATCHED"] = f(100 * (steps[4][1] - len(ev)) / steps[4][1], 1)
n_ev_all = len(raw); n_matched = int(raw[C.LGA_ID].notna().sum())
V["LGA_MATCH_PCT"] = f(100 * n_matched / n_ev_all, 1); V["N_FUZZY"] = str(len(fuzzy))
pd.DataFrame([{"state": k[0], "ngw_lga": k[1], "matched_pcode": v} for k, v in fuzzy.items()]).to_csv(C.OUT / "tables" / "lga_fuzzy_matches.csv", index=False)
unmatched.rename("events").to_csv(C.OUT / "tables" / "lga_unmatched.csv")
ngw.validation_sample(ev, excl_near).to_csv(C.OUT / "label_validation_sample.csv", index=False)
lq = E.label_quality(pd.read_csv(C.LABEL_CODED)) if C.LABEL_CODED.exists() else None
if C.LABEL_CODED.exists():   # Additional file 2: identifiers and labels only (no Nigeria Watch text)
    _c = pd.read_csv(C.LABEL_CODED)
    _c[[x for x in ["id", "in_label", "is_banditry_coder1", "is_banditry_coder2", "is_banditry"] if x in _c]].to_csv(
        C.OUT / "tables" / "Label_validation_coded.csv", index=False)
if lq:
    V["LABEL_PRECISION"] = f(100 * lq["precision"], 1) + "%"
    lo_, hi_ = lq["precision_ci"]
    V["LABEL_SENTENCE"] = (f"Of {lq['n_coded_in']} randomly drawn retained incidents, {100 * lq['precision']:.1f}% "
                           f"(95% Wilson interval {100 * lo_:.1f}% to {100 * hi_:.1f}%) were confirmed as banditry, while "
                           f"{100 * lq['missed_share']:.1f}% of {lq['n_coded_out']} excluded near-misses were in fact "
                           f"bandit-initiated and had been removed in error.")
    if "kappa" in lq:
        V["LABEL_SENTENCE"] += (f" Two coders labelled {lq['n_double']} incidents independently; they agreed on "
                                f"{100 * lq['raw_agree']:.1f}% (Cohen's kappa {lq['kappa']:.2f}), and disagreements were "
                                f"settled by discussion before the figures above were computed.")
    else:
        V["LABEL_SENTENCE"] += " [AUTHORS: report agreement between two independent coders (Cohen's kappa) if available.]"
else:
    V["LABEL_PRECISION"] = "[PENDING HAND CODING]"
    V["LABEL_SENTENCE"] = "[AUTHORS: code outputs/label_validation_sample.csv by hand, save it as label_validation_coded.csv and re-run.]"

ev["year"] = ev["event_date"].dt.year
yr = ev.groupby("year").size()
V["EVENTS_FIRST_YEAR"] = f"{yr.get(2013, 0):,}"; V["PEAK_YEAR"] = str(int(yr.idxmax())); V["PEAK_COUNT"] = f"{yr.max():,}"
V["FATALITIES_TOTAL"] = f"{int(ev['fatalities'].sum()):,}"
V["PCT_NW"] = f(100 * ev[C.STATE_NAME].isin(C.NORTH_WEST).mean(), 1)
V["N_LGA_ANY"] = f"{ev[C.LGA_ID].nunique():,}"
top_states = ev.groupby(C.STATE_NAME).size().sort_values(ascending=False)
V["TOP_STATES"] = ", ".join(f"{s} ({n:,})" for s, n in top_states.head(5).items())

# --------------------------------------------------------------------------- panel
say("Building the LGA-month panel")
W, wobj = E.queen_weights(lga)
cov = pd.read_csv(C.LGA_COVARIATES) if C.LGA_COVARIATES.exists() else None
sind = pd.read_csv(C.STATE_INDICATORS) if C.STATE_INDICATORS.exists() else None
panel, groups, Y, months = E.build_panel(ev, lga, W, cov, sind)
feats = sum(groups.values(), [])
V["N_FEATURES"] = str(len(feats)); V["N_PANEL"] = f"{len(panel):,}"
V["ZERO_SHARE"] = f(100 * (panel.y == 0).mean(), 1)
V["MEAN_Y"] = f(panel.y.mean(), 3); V["VAR_Y"] = f(panel.y.var(), 2)

# --------------------------------------------------------------------------- spatial and temporal structure
say("Spatial autocorrelation and seasonality")
from esda.moran import Moran, Moran_Local
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.diagnostic import acorr_ljungbox
tot = pd.Series(Y.sum(1), index=lga[C.LGA_ID])
wobj.transform = "r"
mi = Moran(np.log1p(tot.values), wobj, permutations=999)
V["MORAN_I"] = f(mi.I, 3); V["MORAN_P"] = "≤ 0.001" if mi.p_sim <= 0.001 else f"= {mi.p_sim:.3f}"
ml = Moran_Local(np.log1p(tot.values), wobj, permutations=999, seed=C.RANDOM_STATE)
lab = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
lisa = np.where(ml.p_sim < 0.05, pd.Series(ml.q).map(lab).values, "Not significant")
V["N_HH"] = str(int((lisa == "High-High").sum()))
hh = lga.loc[lisa == "High-High", C.STATE_NAME].value_counts()
V["HH_STATES"] = ", ".join(f"{s} ({n})" for s, n in hh.head(6).items()) or "none"
monthly = pd.Series(Y.sum(0), index=months)
stl = STL(monthly.values, period=12, robust=True).fit()
seas = pd.Series(stl.seasonal, index=months).groupby(months.month).mean()
mn = {i: m for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                  "September", "October", "November", "December"], 1)}
V["SEASON_PEAK"] = " and ".join(mn[m] for m in seas.nlargest(2).index)
V["SEASON_LOW"] = " and ".join(mn[m] for m in seas.nsmallest(2).index)
dry = monthly[monthly.index.month.isin(C.DRY_MONTHS)].mean(); wet = monthly[~monthly.index.month.isin(C.DRY_MONTHS)].mean()
V["DRY_WET_RATIO"] = f(dry / wet, 2)
lb = acorr_ljungbox(monthly.values, lags=[12], return_df=True)
V["LB_Q"] = f(lb["lb_stat"].iloc[0], 1); V["LB_P"] = "< 0.001" if lb["lb_pvalue"].iloc[0] < 0.001 else f"= {lb['lb_pvalue'].iloc[0]:.3f}"
FG.temporal(monthly, stl, C.OUT / "figures" / "fig2_temporal.png")
FG.lga_maps(lga, tot, lisa, C.OUT / "figures" / "fig3_lga_maps.png")
pass  # Fig. 2 is drawn by make_static_figs.py once all results exist

# --------------------------------------------------------------------------- state risk tiers (K-Means)
say("State-level clustering")
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
st = ev.groupby(C.STATE_NAME).agg(events=("fatalities", "size"), fatalities=("fatalities", "sum"))
st = st.reindex(lga[C.STATE_NAME].unique()).fillna(0)
area = lga.groupby(C.STATE_NAME)["area_km2"].sum()
st["events_per_1000km2"] = st.events / area * 1000
st["fatalities_per_event"] = (st.fatalities / st.events.replace(0, np.nan)).fillna(0)
st["share_lgas_affected"] = ev.groupby(C.STATE_NAME)[C.LGA_ID].nunique().reindex(st.index).fillna(0) / lga.groupby(C.STATE_NAME).size()
cl_feats = ["events_per_1000km2", "fatalities_per_event", "share_lgas_affected"]
if cov is not None and any("pop" in c.lower() for c in cov.columns):
    pc = [c for c in cov.columns if "pop" in c.lower()][0]
    pop = cov.merge(lga[[C.LGA_ID, C.STATE_NAME]]).groupby(C.STATE_NAME)[pc].sum()
    st["events_per_100k"] = st.events / pop.reindex(st.index) * 1e5
    cl_feats[0] = "events_per_100k"
if sind is not None:
    for c in sind.select_dtypes("number").columns:
        st[c] = sind.set_index(C.STATE_NAME)[c].reindex(st.index); cl_feats.append(c)
Z = StandardScaler().fit_transform(np.log1p(st[cl_feats].clip(lower=0).fillna(0)))
sil = {k: silhouette_score(Z, KMeans(k, n_init=100, random_state=C.RANDOM_STATE).fit_predict(Z)) for k in range(2, 7)}
k = max(sil, key=sil.get); V["K_BEST"] = str(k); V["SIL_BEST"] = f(sil[k], 2)
km = KMeans(k, n_init=100, random_state=C.RANDOM_STATE).fit(Z)
st["cluster"] = km.labels_
order = st.groupby("cluster")[cl_feats[0]].mean().sort_values(ascending=False).index
names = {2: ["Higher risk", "Lower risk"], 3: ["High risk", "Medium risk", "Low risk"]}.get(k, [f"Tier {i + 1}" for i in range(k)])
st["tier"] = st.cluster.map({c: names[i] for i, c in enumerate(order)})
rng = np.random.default_rng(C.RANDOM_STATE); jac = {c: [] for c in st.cluster.unique()}
for _ in range(50 if FAST else 200):  # bootstrap stability (Hennig 2007)
    idx = rng.choice(len(st), len(st), replace=True)
    lb_ = KMeans(k, n_init=10, random_state=int(rng.integers(1e9))).fit_predict(Z[idx])
    for c in jac:
        A = set(np.where(st.cluster.values == c)[0]) & set(idx)
        if not A: continue
        best = max(len(A & set(idx[lb_ == j])) / len(A | set(idx[lb_ == j])) for j in range(k))
        jac[c].append(best)
V["JACCARD_MIN"] = f(min(np.mean(v) for v in jac.values()), 2)
ct = (st.reset_index().rename(columns={"index": "State", C.STATE_NAME: "State"})
      .groupby("tier").agg(States=("State", lambda s: ", ".join(sorted(s))), n=("State", "size"),
                           **{"Events per 1,000 km2": ("events_per_1000km2", "mean"),
                              "Fatalities per event": ("fatalities_per_event", "mean")})
      .reindex(names).reset_index())
ct["Events per 1,000 km2"] = ct["Events per 1,000 km2"].map(lambda x: f(x, 1))
ct["Fatalities per event"] = ct["Fatalities per event"].map(lambda x: f(x, 2))
ct = ct.rename(columns={"tier": "Tier", "n": "States (n)"})[["Tier", "States (n)", "Events per 1,000 km2", "Fatalities per event", "States"]]
table("state_tiers", ct, "State risk tiers from K-Means clustering")
V["HIGH_TIER_STATES"] = ct.iloc[0]["States"]

# --------------------------------------------------------------------------- forecasting
say("Tuning and fitting models")
yrs = panel.period.dt.year
train, valid = panel[yrs < C.VALID_YEAR], panel[yrs == C.VALID_YEAR]
test = panel[yrs.isin(C.TEST_YEARS)]
models, preds, best = E.tune_and_fit(train, valid, test, feats)
full = pd.concat([train, valid])
base = E.baseline_preds(test, full)
say("Negative binomial and hurdle baselines")
extra, extra_info = E.fit_extra_count_models(full, test, feats)
V["NB_ALPHA"] = f(extra_info["nb_alpha"], 2)
allp = {**{k: np.nan_to_num(v) for k, v in base.items()}, **extra, **preds}
say("Rolling-origin cross-validation")
cv = E.rolling_cv(panel[yrs < min(C.TEST_YEARS)], feats, best)
rows = []
for name, mu in allp.items():
    m = E.metrics(test.y.values, mu)
    c = cv.get(name, [])
    cvd = [x["Deviance"] for x in c]
    rows.append({"Model": name, "MAE": m["MAE"], "RMSE": m["RMSE"], "Poisson deviance": m["Deviance"], "R2": m["R2"],
                 "CV deviance (mean ± SD)": f"{np.mean(cvd):.3f} ± {np.std(cvd):.3f}" if cvd else "n/a"})
mt = pd.DataFrame(rows)
V["N_TEST"] = f"{len(test):,}"; V["VAR_TEST"] = f(test.y.var(), 3)
basenames = list(base)
bb = mt[mt.Model.isin(basenames)].sort_values("MAE").iloc[0]
xg = mt[mt.Model == "XGBoost"].iloc[0]
best_model = mt.sort_values("Poisson deviance").iloc[0]["Model"]
for k_, col in [("XGB_MAE", "MAE"), ("XGB_RMSE", "RMSE"), ("XGB_DEV", "Poisson deviance"), ("XGB_R2", "R2")]:
    V[k_] = f(xg[col], 3)
V["BEST_BASE"] = bb.Model.lower() + (" rule" if bb.Model in ("Persistence", "Seasonal naive") else ""); V["BEST_BASE_MAE"] = f(bb.MAE, 3)
V["MAE_GAIN_PCT"] = f(100 * (bb.MAE - xg.MAE) / bb.MAE, 1)
ci = E.cluster_bootstrap_mae_diff(test, allp["XGBoost"], allp[bb.Model], reps=200 if FAST else 1000)
V["MAE_DIFF_CI"] = f"{ci[0]:.3f} to {ci[1]:.3f}"
xcv = [x["Deviance"] for x in cv["XGBoost"]]
V["XGB_CV_DEV"] = f"{np.mean(xcv):.3f} ± {np.std(xcv):.3f}"
bd = mt[mt.Model.isin(basenames)].sort_values("Poisson deviance").iloc[0]
V["BEST_BASE_DEV_NAME"] = bd.Model.lower(); V["BEST_BASE_DEV"] = f(bd["Poisson deviance"], 3)
V["DEV_GAIN_PCT"] = f(100 * (bd["Poisson deviance"] - xg["Poisson deviance"]) / bd["Poisson deviance"], 1)
dci = E.cluster_bootstrap_dev_diff(test, allp["XGBoost"], allp[bd.Model], reps=200 if FAST else 1000)
V["DEV_DIFF_CI"] = f"{dci[0]:.3f} to {dci[1]:.3f}"
V["ZERO_MAE"] = f(test.y.mean(), 3)
V["TEST_MEDIAN"] = f(test.y.median(), 0)
if ci[1] < 0:
    mae_part = (f"XGBoost also had a lower MAE than the {V['BEST_BASE']} ({V['XGB_MAE']} against {V['BEST_BASE_MAE']}; "
                f"95% interval for the difference {V['MAE_DIFF_CI']}).")
elif ci[0] > 0:
    mae_part = (f"On MAE the ranking reverses: the {V['BEST_BASE']} scored {V['BEST_BASE_MAE']} against {V['XGB_MAE']} for XGBoost "
                f"(95% interval for the difference {V['MAE_DIFF_CI']}). This is expected for such sparse counts. The median "
                f"LGA-month count is {V['TEST_MEDIAN']}, so MAE rewards forecasts close to zero: a forecast of zero for every "
                f"LGA-month would score an MAE of {V['ZERO_MAE']}, better than every model in Table 5, while giving no warning at all.")
else:
    mae_part = (f"On MAE the two were not clearly different ({V['XGB_MAE']} against {V['BEST_BASE_MAE']}; 95% interval for the "
                f"difference {V['MAE_DIFF_CI']}).")
if dci[1] < 0:
    dev_part = (f"On Poisson deviance, the scoring rule suited to count forecasts, XGBoost scored {V['XGB_DEV']} against "
                f"{V['BEST_BASE_DEV']} for the best baseline, the {V['BEST_BASE_DEV_NAME']}, a reduction of {V['DEV_GAIN_PCT']}% "
                f"(95% cluster-bootstrap interval for the difference {V['DEV_DIFF_CI']}).")
else:
    dev_part = (f"On Poisson deviance XGBoost scored {V['XGB_DEV']} against {V['BEST_BASE_DEV']} for the {V['BEST_BASE_DEV_NAME']} "
                f"(95% interval for the difference {V['DEV_DIFF_CI']}), so the gain over this baseline is not clear.")
_nm = lambda m: {"Negative binomial GLM": "negative binomial GLM", "Hurdle (logit + Poisson)": "hurdle model", "Poisson GLM": "Poisson GLM"}[m]
sm_ = mt[mt.Model.isin(["Negative binomial GLM", "Hurdle (logit + Poisson)", "Poisson GLM"])].sort_values("Poisson deviance").iloc[0]
V["BEST_STAT"] = sm_.Model; V["BEST_STAT_DEV"] = f(sm_["Poisson deviance"], 3)
sci = E.cluster_bootstrap_dev_diff(test, allp["XGBoost"], allp[sm_.Model], reps=200 if FAST else 1000)
V["STAT_DIFF_CI"] = f"{sci[0]:.3f} to {sci[1]:.3f}"
V["STAT_GAIN_PCT"] = f(100 * (sm_["Poisson deviance"] - xg["Poisson deviance"]) / sm_["Poisson deviance"], 1)
if sci[1] < 0:
    V["STAT_SENTENCE"] = (f"Against the best statistical count model, the {_nm(sm_.Model)} (deviance {V['BEST_STAT_DEV']}), "
                          f"XGBoost still reduced deviance by {V['STAT_GAIN_PCT']}% (95% interval for the difference {V['STAT_DIFF_CI']}).")
elif sci[0] > 0:
    V["STAT_SENTENCE"] = (f"The best statistical count model, the {_nm(sm_.Model)}, scored better than XGBoost "
                          f"(deviance {V['BEST_STAT_DEV']}; 95% interval for the difference {V['STAT_DIFF_CI']}).")
else:
    V["STAT_SENTENCE"] = (f"The best statistical count model, the {_nm(sm_.Model)}, came close (deviance {V['BEST_STAT_DEV']}), "
                          f"and the interval for its difference from XGBoost ({V['STAT_DIFF_CI']}) includes zero, so the two are not clearly different.")
V["MODEL_SENTENCE"] = dev_part + " " + mae_part
V["BEST_MODEL"] = best_model
cvm = np.mean(xcv)
if abs(cvm - xg["Poisson deviance"]) / xg["Poisson deviance"] < 0.2:
    V["CV_SENTENCE"] = "This is close to the test value, so the model does not appear to have overfitted the training years."
else:
    V["CV_SENTENCE"] = ("This differs noticeably from the test value, which points to a shift in the pattern of banditry between "
                        f"the training years and {C.TEST_YEARS[0]} to {C.TEST_YEARS[-1]} and argues for regular retraining.")
for c in ["MAE", "RMSE", "Poisson deviance", "R2"]:
    mt[c] = mt[c].map(lambda x: f(x, 3))
table("model_performance", mt, f"Out-of-sample performance, test period {C.TEST_YEARS[0]} to {C.TEST_YEARS[-1]} (LGA-months)")
V["XGB_PARAMS"] = ", ".join(f"{a} = {b}" for a, b in best["XGBoost"][0].items()) + f", trees = {int(best['XGBoost'][1] * 1.1)}"

say("Hotspot ranking")
hs = {n: E.hotspot_scores(test, allp[n], lga, C.TOP_K).mean(numeric_only=True) for n in ["XGBoost", bb.Model, "Seasonal naive"]}
V["P_AT_K"] = f(hs["XGBoost"]["precision_at_k"], 2); V["PAI_K"] = f(hs["XGBoost"]["PAI"], 1)
V["HIT_K"] = f(100 * hs["XGBoost"]["hit_rate"], 1); V["SPEARMAN_LGA"] = f(hs["XGBoost"]["spearman"], 2)
V["P_AT_K_BASE"] = f(hs[bb.Model]["precision_at_k"], 2); V["PAI_K_BASE"] = f(hs[bb.Model]["PAI"], 1)
V["TOP_K"] = str(C.TOP_K)

say("Ablation")
g, n = best["XGBoost"]
abl = []
for grp, cols in groups.items():
    keep = [c for c in feats if c not in cols]
    m = E.fit_xgb(full[keep], full.y, params=g, n_estimators=int(n * 1.1))[0]
    r = E.metrics(test.y.values, m.predict(test[keep]))
    abl.append({"Feature group removed": grp, "Features removed": len(cols), "MAE": r["MAE"], "Poisson deviance": r["Deviance"],
                "Change in deviance (%)": 100 * (r["Deviance"] - xg["Poisson deviance"]) / xg["Poisson deviance"]})
for grp, cols in [("coordinates (lat, lon)", ["lat", "lon"])]:
    keep = [c for c in feats if c not in cols]
    m_nc = E.fit_xgb(full[keep], full.y, params=g, n_estimators=int(n * 1.1))[0]
    mu_nc = m_nc.predict(test[keep]); r = E.metrics(test.y.values, mu_nc)
    abl.append({"Feature group removed": grp, "Features removed": len(cols), "MAE": r["MAE"], "Poisson deviance": r["Deviance"],
                "Change in deviance (%)": 100 * (r["Deviance"] - xg["Poisson deviance"]) / xg["Poisson deviance"]})
    V["NOCOORD_PCT"] = f(abl[-1]["Change in deviance (%)"], 1); V["NOCOORD_DEV"] = f(r["Deviance"], 3)
    import shap as _sh
    _smp = test[keep].sample(min(3000, len(test)), random_state=1)
    _imp = pd.Series(np.abs(_sh.TreeExplainer(m_nc).shap_values(_smp)).mean(0), index=keep).sort_values(ascending=False)
    NOCOORD_TOP = list(_imp.index[:3])
    _hsn = E.hotspot_scores(test, mu_nc, lga, C.TOP_K).mean(numeric_only=True)
    V["NOCOORD_HIT_K"] = f(100 * _hsn["hit_rate"], 1)
ab = pd.DataFrame(abl).sort_values("Change in deviance (%)", ascending=False)
V["ABL_TOP"] = ab.iloc[0]["Feature group removed"]; V["ABL_TOP_PCT"] = f(ab.iloc[0]["Change in deviance (%)"], 1)
V["ABL_SECOND"] = ab.iloc[1]["Feature group removed"]; V["ABL_SECOND_PCT"] = f(ab.iloc[1]["Change in deviance (%)"], 1)
for c in ["MAE", "Poisson deviance", "Change in deviance (%)"]:
    ab[c] = ab[c].map(lambda x: f(x, 3 if c != "Change in deviance (%)" else 1))
table("ablation", ab, "Ablation: XGBoost refitted without each feature group (test period)")

# --------------------------------------------------------------------------- SHAP
say("SHAP explanations")
import shap
xgbm = models["XGBoost"]
Xs = test[feats].sample(min(8000 if not FAST else 3000, len(test)), random_state=C.RANDOM_STATE)
expl = shap.TreeExplainer(xgbm)
sv = expl.shap_values(Xs)
imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
V["SHAP_TOP1"], V["SHAP_TOP2"], V["SHAP_TOP3"] = imp.index[:3]
LABELS = {"lag1": "events in the LGA last month", "lag2": "events two months earlier", "lag3": "events three months earlier",
          "lag12": "events in the same month last year", "roll3": "the LGA's mean over the last three months",
          "roll6": "the LGA's mean over the last six months", "roll12": "the LGA's mean over the last twelve months",
          "fatal_roll3": "recent fatalities in the LGA", "hist_mean": "the LGA's long-run monthly average",
          "months_since_event": "time since the last event in the LGA", "nb_lag1": "events in bordering LGAs last month",
          "nb_roll3": "recent activity in bordering LGAs", "state_roll3_excl": "recent activity elsewhere in the state",
          "month_sin": "calendar month", "month_cos": "calendar month", "dry_season": "the dry-season flag",
          "log_area": "LGA area", "lat": "latitude", "lon": "longitude", "dist_border_km": "distance to the international border",
          "log_population": "LGA population", "state_mpi_poverty": "the state poverty rate"}
for i in range(3):
    V[f"SHAP_TOP{i + 1}_LABEL"] = LABELS.get(imp.index[i], imp.index[i]) + f" ({imp.index[i]})"
V["NOCOORD_TOP3"] = ", ".join(LABELS.get(x, x) + f" ({x})" for x in NOCOORD_TOP)
_st = next((c for c in imp.index if c in groups["static"]), None)
V["SHAP_TOP_STATIC"] = (LABELS.get(_st, _st) + f" ({_st})") if _st else "none"
i_dry = feats.index("dry_season"); dmask = Xs["dry_season"].values == 1
V["DRY_EFFECT_PCT"] = f(100 * (np.exp(sv[dmask, i_dry].mean() - sv[~dmask, i_dry].mean()) - 1), 0)
gshare = {gname: np.abs(sv[:, [feats.index(c) for c in cols]]).sum() for gname, cols in groups.items()}
tot_s = sum(gshare.values()); gshare = {k_: 100 * v_ / tot_s for k_, v_ in gshare.items()}
for k_, v_ in gshare.items():
    V[f"SHAP_SHARE_{k_.upper()}"] = f(v_, 0)
dom = max(gshare, key=gshare.get)
desc = {"temporal": "each LGA's own recent history", "spatial": "activity in neighbouring LGAs and the rest of the state",
        "seasonal": "the calendar", "static": "fixed features of the LGA such as its size and location"}
V["SIGNAL_SENTENCE"] = (f"The largest share of the forecasting signal comes from {desc[dom]}, which accounts for {gshare[dom]:.0f}% of the total "
                        f"absolute SHAP attribution; the temporal, spatial, seasonal and static groups contribute "
                        f"{gshare['temporal']:.0f}%, {gshare['spatial']:.0f}%, {gshare['seasonal']:.0f}% and {gshare['static']:.0f}% respectively.")
V["SHAP_RANK_DRY"] = str(list(imp.index).index("dry_season") + 1)
pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.values}).to_csv(C.OUT / "tables" / "shap_importance.csv", index=False)
FG.shap_summary(sv, Xs, C.OUT / "figures" / "fig4_shap_summary.png")
dep = [c for c in ["nb_roll3", "dist_border_km", "months_since_event"] if c in feats]
FG.shap_dependence(sv, Xs, dep, C.OUT / "figures" / "fig5_shap_dependence.png")
i_db = list(Xs.columns).index("dist_border_km")
near = Xs["dist_border_km"] < Xs["dist_border_km"].quantile(0.25)
V["BORDER_SHAP_NEAR"] = f(sv[near.values, i_db].mean(), 3); V["BORDER_SHAP_FAR"] = f(sv[~near.values, i_db].mean(), 3)
ranks = []  # explanation stability across rolling folds
for yr_ in C.CV_YEARS:
    tr = panel[panel.period.dt.year < yr_]; te = panel[panel.period.dt.year == yr_]
    mm = E.fit_xgb(tr[feats], tr.y, params=g, n_estimators=n)[0]
    s2 = shap.TreeExplainer(mm).shap_values(te[feats].sample(min(3000, len(te)), random_state=1))
    ranks.append(pd.Series(np.abs(s2).mean(0), index=feats).reindex(imp.index))
rho = [E.stats.spearmanr(imp.values, r.values).correlation for r in ranks]
V["SHAP_STABILITY"] = f(np.mean(rho), 2)

# --------------------------------------------------------------------------- risk tiers 2023
say("Risk map and early warning")
last = test[test.period.dt.year == C.TEST_YEARS[-1]].assign(mu=allp["XGBoost"][(test.period.dt.year == C.TEST_YEARS[-1]).values])
ann = last.groupby(C.LGA_ID)[["mu", "y"]].sum().reindex(lga[C.LGA_ID]).fillna(0)
rank = ann.mu.rank(ascending=False, method="first") / len(ann)
cut = np.cumsum(list(C.TIERS.values()))
tier = np.select([rank <= cut[0], rank <= cut[1], rank <= cut[2]], list(C.TIERS), "Low")
FG.risk_maps(lga, tier, ann.y.values, C.OUT / "figures" / "fig6_risk_map.png")
V["N_CRIT"], V["N_HIGH"], V["N_MON"] = (str(int((tier == t).sum())) for t in C.TIERS)
V["CRIT_SHARE_EVENTS"] = f(100 * ann.y[tier == "Critical"].sum() / max(ann.y.sum(), 1), 1)
V["CRIT_SHARE_AREA"] = f(100 * lga.area_km2[tier == "Critical"].sum() / lga.area_km2.sum(), 1)
tl = lga.assign(pred=ann.mu.values, obs=ann.y.values, tier=tier).sort_values("pred", ascending=False)
_t5 = [f"{a} ({b})" for a, b in tl[[C.LGA_NAME, C.STATE_NAME]].head(5).values]
V["TOP5_LGAS"] = ", ".join(_t5[:-1]) + " and " + _t5[-1]
V["CRIT_STATES"] = ", ".join(f"{s} ({n})" for s, n in tl[tl.tier == "Critical"][C.STATE_NAME].value_counts().items())
tt = tl.head(15)[[C.LGA_NAME, C.STATE_NAME, "pred", "obs", "tier"]].copy()
tt.columns = ["LGA", "State", f"Predicted events {C.TEST_YEARS[-1]}", f"Observed events {C.TEST_YEARS[-1]}", "Tier"]
tt = tt.astype(object); tt.iloc[:, 2] = [f(x, 1) for x in tt.iloc[:, 2]]; tt.iloc[:, 3] = [str(int(x)) for x in tt.iloc[:, 3]]
table("top_lgas", tt, f"Fifteen LGAs with the highest forecast banditry activity, {C.TEST_YEARS[-1]}")

# --------------------------------------------------------------------------- early warning
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, brier_score_loss
thr_tr = E.surge_thresholds(train)  # surge = month at or above the LGA's 90th percentile (minimum 1)
m_tr, _ = E.fit_xgb(train[feats], train.y, params=g, n_estimators=n)
va_thr = valid[C.LGA_ID].map(thr_tr).fillna(1).values
p_va = E.surge_prob(m_tr.predict(valid[feats]), va_thr)
ev_va = (valid.y.values >= va_thr).astype(int)
cands = np.linspace(0.05, 0.9, 35)
cut_p = cands[np.argmax([f1_score(ev_va, p_va >= c, zero_division=0) for c in cands])]
thr_full = E.surge_thresholds(full)
te_thr = test[C.LGA_ID].map(thr_full).fillna(1).values
p_te = E.surge_prob(allp["XGBoost"], te_thr)
ev_te = (test.y.values >= te_thr).astype(int)
alert = p_te >= cut_p
V["EW_BASE_RATE"] = f(100 * ev_te.mean(), 1); V["EW_CUT"] = f(cut_p, 2)
V["EW_PREC"] = f(precision_score(ev_te, alert, zero_division=0), 2); V["EW_REC"] = f(recall_score(ev_te, alert), 2)
V["EW_F1"] = f(f1_score(ev_te, alert), 2); V["EW_AP"] = f(average_precision_score(ev_te, p_te), 2)
V["EW_BRIER"] = f(brier_score_loss(ev_te, p_te), 3)
bins = np.array([0, .02, .05, .1, .2, .3, .5, 1.0001])
bi = np.digitize(p_te, bins) - 1
cal = pd.DataFrame({"b": bi, "p": p_te, "o": ev_te}).groupby("b").agg(p=("p", "mean"), o=("o", "mean"), n=("o", "size")).reset_index()
V["EW_ECE"] = f((cal.n * (cal.p - cal.o).abs()).sum() / cal.n.sum(), 3)
V["EW_CAL_TOP"] = f(cal.iloc[-1].o, 2); V["EW_CAL_TOP_P"] = f(cal.iloc[-1].p, 2); V["EW_CAL_TOP_N"] = str(int(cal.iloc[-1].n))
V["EW_MEAN_P"] = f(100 * p_te.mean(), 1)
FG.calibration(cal, C.OUT / "figures" / "fig7b_calibration.png")
V["EW_FALSE_ALARM"] = f(100 * (1 - precision_score(ev_te, alert, zero_division=0)), 0); V["EW_MISS"] = f(100 * (1 - recall_score(ev_te, alert)), 0)
V["EW_LIFT"] = f(average_precision_score(ev_te, p_te) / ev_te.mean(), 1)
curves = {"XGBoost": (*precision_recall_curve(ev_te, p_te)[1::-1], average_precision_score(ev_te, p_te))}
for nm, sc in [("Seasonal naive", np.nan_to_num(test.lag12.values)), ("Persistence", np.nan_to_num(test.lag1.values))]:
    pr, rc, _ = precision_recall_curve(ev_te, sc)
    curves[nm] = (rc, pr, average_precision_score(ev_te, sc))
V["EW_AP_SNAIVE"] = f(curves["Seasonal naive"][2], 2); V["EW_AP_PERS"] = f(curves["Persistence"][2], 2)
pers_alert = np.nan_to_num(test.lag1.values) >= te_thr
sn_alert = np.nan_to_num(test.lag12.values) >= te_thr
V["EW_PREC_SN"] = f(precision_score(ev_te, sn_alert, zero_division=0), 2); V["EW_REC_SN"] = f(recall_score(ev_te, sn_alert), 2)
V["EW_F1_SN"] = f(f1_score(ev_te, sn_alert), 2)
V["EW_PREC_PERS"] = f(precision_score(ev_te, pers_alert, zero_division=0), 2); V["EW_REC_PERS"] = f(recall_score(ev_te, pers_alert), 2)
FG.pr_curves(curves, ev_te.mean(), C.OUT / "figures" / "fig7_early_warning.png")
ew = pd.DataFrame([
    {"Method": "XGBoost surge probability", "Precision": V["EW_PREC"], "Recall": V["EW_REC"], "F1": V["EW_F1"], "Average precision": V["EW_AP"]},
    {"Method": "Persistence (alert if last month was a surge)", "Precision": V["EW_PREC_PERS"], "Recall": V["EW_REC_PERS"],
     "F1": f(f1_score(ev_te, pers_alert), 2), "Average precision": V["EW_AP_PERS"]},
    {"Method": "Seasonal naive (alert if the same month last year was a surge)", "Precision": V["EW_PREC_SN"], "Recall": V["EW_REC_SN"],
     "F1": V["EW_F1_SN"], "Average precision": V["EW_AP_SNAIVE"]},
])
table("early_warning", ew, f"One-month-ahead surge alerts, test period (base rate {V['EW_BASE_RATE']}%)")

# --------------------------------------------------------------------------- north-west sensitivity
nw = test[C.STATE_NAME if C.STATE_NAME in test else "state"].isin(C.NORTH_WEST).values
V["NW_XGB_MAE"] = f(np.mean(np.abs(test.y.values[nw] - allp["XGBoost"][nw])), 3)
V["NW_BASE_MAE"] = f(np.mean(np.abs(test.y.values[nw] - allp[bb.Model][nw])), 3)

if dci[1] < 0:
    V["CONCLUSION_SENTENCE"] = (f"XGBoost reduced Poisson deviance by {V['DEV_GAIN_PCT']}% relative to the best simple baseline, "
                                f"its top {C.TOP_K} LGAs captured {V['HIT_K']}% of incidents (PAI {V['PAI_K']}), and its surge "
                                f"alerts reached an average precision of {V['EW_AP']} against a base rate of {V['EW_BASE_RATE']}%")
else:
    V["CONCLUSION_SENTENCE"] = (f"XGBoost did not clearly beat the best simple baseline on deviance, but its surge alerts reached "
                                f"an average precision of {V['EW_AP']} against {V['EW_AP_PERS']} for persistence")
V["RUN_DATE"] = time.strftime("%Y-%m-%d")
V["TEST_Y1"], V["TEST_Y2"] = str(C.TEST_YEARS[0]), str(C.TEST_YEARS[-1]); V["VALID_Y"] = str(C.VALID_YEAR)
V["TRAIN_END_Y"] = str(C.VALID_YEAR - 1); V["DATA_END"] = pd.Period(C.END, "M").strftime("%B %Y"); V["LAST_YEAR"] = str(C.LAST_YEAR)
V["CV_FIRST"], V["CV_LAST"] = str(C.CV_YEARS[0]), str(C.CV_YEARS[-1])
joblib_path = C.OUT / "models"; joblib_path.mkdir(exist_ok=True)
models["XGBoost"].save_model(str(joblib_path / "xgb_monthly.ubj"))
test[feats + [C.LGA_ID, "period", "y"]].to_pickle(joblib_path / "test_frame.pkl")
json.dump({"feats": feats, "groups": groups, "params": best["XGBoost"][0], "n_trees": int(best["XGBoost"][1] * 1.1),
           "ew_cut": float(cut_p)}, open(joblib_path / "meta.json", "w"))
json.dump({"values": V, "tables": TABLES}, open(C.OUT / "results.json", "w"), indent=1, ensure_ascii=False)
say(f"Done. {len(V)} values and {len(TABLES)} tables written to outputs/results.json")
