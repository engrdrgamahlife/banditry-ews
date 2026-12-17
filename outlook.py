"""12-month LGA outlook: a direct model that forecasts each LGA's total fatal banditry incidents
for the next calendar year, tested honestly on the last complete year before it is used.

    python outlook.py          (after run_all.py; adds values, tables and a figure to outputs/results.json)

Design
- Origin month o: features use data up to the end of month o-1 (the same leakage-free features as
  the monthly model). Target: incidents in months o .. o+11.
- Tuning: train on origins whose 12-month window ends by Dec (Y-2), validate on origin Jan (Y-1).
- Backtest: train on origins whose window ends by Dec (Y-1), forecast origin Jan (Y), compare with year Y.
- Outlook: train on every origin with a complete window, forecast origin Jan (Y+1).
- Uncertainty: negative binomial 80% intervals, dispersion estimated on the backtest year.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

import config as C
import estml as E
import ngw
import figures as FG

H = C.OUTLOOK_HORIZON
R = json.load(open(C.OUT / "results.json", encoding="utf-8"))
V, TABLES = R["values"], R["tables"]


def f(x, d=2):
    return f"{x:,.{d}f}"


def table(name, df, title):
    df.to_csv(C.OUT / "tables" / f"{name}.csv", index=False)
    TABLES[name] = {"title": title, "header": list(map(str, df.columns)),
                    "rows": [[str(v) for v in r] for r in df.astype(object).values.tolist()]}


lga = E.load_boundaries()
raw, *_ = ngw.load(C.NGW_DIR)
raw, *_ = ngw.match_lgas(raw, lga)
ev, *_ = ngw.label(raw)
ev = ev[ev[C.LGA_ID].notna()].copy()
W, _ = E.queen_weights(lga)
END_P = pd.Period(C.END[:7], "M")
GAP = 12 - END_P.month                      # 0 when the data end in December
panel, groups, Y, months = E.build_panel(ev, lga, W, extra_months=1 + GAP)
feats = sum(groups.values(), [])
T_obs = Y.shape[1] - 1 - GAP              # trailing columns are empty future months
mindex = {m: t for t, m in enumerate(months)}
idx = {p: i for i, p in enumerate(lga[C.LGA_ID])}
cum = np.concatenate([np.zeros((Y.shape[0], 1)), np.cumsum(Y[:, :T_obs], axis=1)], axis=1)
t_row = panel["period"].map(mindex).values
i_row = panel[C.LGA_ID].map(idx).values
ok = t_row + H <= T_obs
panel["y12"] = np.where(ok, cum[i_row, np.minimum(t_row + H, T_obs)] - cum[i_row, np.minimum(t_row, T_obs)], np.nan)

# Data may end before December. Then the outlook still targets the next calendar year, and every
# origin (training, tuning, backtest, outlook) uses features that stop GAP months before it.
OUT_Y = END_P.year + 1                      # calendar year forecast
BT_Y = END_P.year if GAP == 0 else END_P.year - 1   # last complete calendar year, used for the backtest
MN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
def data_to(year):                          # last month of data behind a January origin of `year`
    p = pd.Period(f"{year}-01", "M") - 1 - GAP
    return f"{MN[p.month - 1]} {p.year}"
if GAP:
    sh = panel[[C.LGA_ID, "period"] + feats].copy(); sh["period"] = sh["period"] + GAP
    panel = panel[[C.LGA_ID, "period", "y12"]].merge(sh, on=[C.LGA_ID, "period"], how="inner")
Y_last = BT_Y
def origin(year):
    return pd.Period(f"{year}-01", "M")
def window_end_ok(year_end):
    return panel["period"] + (H - 1) <= pd.Period(f"{year_end}-12", "M")

params = dict(max_depth=3, min_child_weight=5)
tr = panel[window_end_ok(Y_last - 2) & panel.y12.notna()]
va = panel[panel.period == origin(Y_last - 1)]
_, n_best = E.fit_xgb(tr[feats], tr.y12, va[feats], va.y12, params)
n_best = max(int(n_best), 50)

# ---------------------------------------------------------------- backtest on the last complete year
trb = panel[window_end_ok(Y_last - 1) & panel.y12.notna()]
teb = panel[panel.period == origin(Y_last)].copy()
mb = E.fit_xgb(trb[feats], trb.y12, params=params, n_estimators=n_best)[0]
teb["mu"] = np.clip(mb.predict(teb[feats]), 1e-6, None)
teb["persist"] = teb["roll12"] * 12          # incidents in the previous 12 months
teb["longrun"] = teb["hist_mean"] * 12       # long-run annual average
y = teb.y12.values
rows = []
area = lga.set_index(C.LGA_ID)["area_km2"]
for name, col in [("XGBoost 12-month model", "mu"), ("Last 12 months (persistence)", "persist"), ("Long-run annual mean", "longrun")]:
    mu = np.clip(teb[col].values, 1e-6, None)
    top = teb.assign(m=mu).nlargest(C.TOP_K, "m")
    hit = top.y12.sum() / max(y.sum(), 1)
    pai = hit / (area.loc[top[C.LGA_ID]].sum() / area.sum())
    rows.append({"Forecast": name, "Poisson deviance": E.poisson_deviance(y, mu), "MAE": float(np.mean(np.abs(y - mu))),
                 "Spearman (LGAs)": stats.spearmanr(y, mu).correlation, f"Share in top {C.TOP_K} (%)": 100 * hit, "PAI": pai})
bt = pd.DataFrame(rows)
xr, pr = bt.iloc[0], bt.iloc[1]
V["BT_YEAR"] = str(BT_Y); V["OUT_YEAR"] = str(OUT_Y); V["BT_DATA_TO"] = data_to(BT_Y); V["OUT_DATA_TO"] = data_to(OUT_Y); V["OUT_GAP"] = str(GAP); V["TUNE_YEAR"] = str(BT_Y - 1); V["OUT_TREES"] = str(n_best)
V["BT_DEV"] = f(xr["Poisson deviance"], 3); V["BT_DEV_PERS"] = f(pr["Poisson deviance"], 3)
V["BT_DEV_LR"] = f(bt.iloc[2]["Poisson deviance"], 3)
V["BT_DEV_GAIN"] = f(100 * (min(pr["Poisson deviance"], bt.iloc[2]["Poisson deviance"]) - xr["Poisson deviance"]) / min(pr["Poisson deviance"], bt.iloc[2]["Poisson deviance"]), 1)
V["BT_SPEARMAN"] = f(xr["Spearman (LGAs)"], 2); V["BT_SPEARMAN_PERS"] = f(pr["Spearman (LGAs)"], 2)
V["BT_HIT"] = f(xr[f"Share in top {C.TOP_K} (%)"], 1); V["BT_HIT_PERS"] = f(pr[f"Share in top {C.TOP_K} (%)"], 1)
V["BT_PAI"] = f(xr["PAI"], 1)
V["BT_PRED_TOTAL"] = f(teb.mu.sum(), 0); V["BT_OBS_TOTAL"] = f(y.sum(), 0)
for c in ["Poisson deviance", "MAE", "Spearman (LGAs)"]:
    bt[c] = bt[c].map(lambda v: f(v, 3))
for c in [f"Share in top {C.TOP_K} (%)", "PAI"]:
    bt[c] = bt[c].map(lambda v: f(v, 1))
table("outlook_backtest", bt, f"Backtest of the 12-month outlook: forecast of {BT_Y} made with data to {data_to(BT_Y)}")

# ---------------------------------------------------------------- rolling-origin backtest over several years
# Each year is forecast by a model trained only on 12-month windows that ended before it. The negative binomial
# dispersion used for a year's intervals is estimated from the residuals of the EARLIER backtest years only,
# so interval coverage is measured out of sample.
def kmom(yv, mv):
    ex = np.sum((yv - mv) ** 2 - mv)
    return float(np.sum(mv ** 2) / ex) if ex > 0 else 1e6
ROLL = list(range(BT_Y - 6, BT_Y + 1))
roll, resid = [], []
for yr in ROLL:
    trr = panel[window_end_ok(yr - 1) & panel.y12.notna()]
    ter = panel[panel.period == origin(yr)].copy()
    mr = E.fit_xgb(trr[feats], trr.y12, params=params, n_estimators=n_best)[0]
    mu_r = np.clip(mr.predict(ter[feats]), 1e-6, None); yv = ter.y12.values
    pe, lr = np.clip(ter.roll12.values * 12, 1e-6, None), np.clip(ter.hist_mean.values * 12, 1e-6, None)
    top = ter.assign(m=mu_r).nlargest(C.TOP_K, "m"); hit = 100 * top.y12.sum() / max(yv.sum(), 1)
    row = {"Year forecast": str(yr), "Observed total": int(yv.sum()), "Predicted total": round(float(mu_r.sum())),
           "Deviance XGBoost": E.poisson_deviance(yv, mu_r), "Deviance last 12 months": E.poisson_deviance(yv, pe),
           "Deviance long-run mean": E.poisson_deviance(yv, lr), "Spearman (LGAs)": stats.spearmanr(yv, mu_r).correlation,
           f"Share in top {C.TOP_K} (%)": hit, "80% coverage (%)": np.nan}
    if len(resid) >= 2:
        k_prev = kmom(np.concatenate([r[0] for r in resid]), np.concatenate([r[1] for r in resid]))
        lo_ = stats.nbinom.ppf(0.10, k_prev, k_prev / (k_prev + mu_r)); hi_ = stats.nbinom.ppf(0.90, k_prev, k_prev / (k_prev + mu_r))
        row["80% coverage (%)"] = 100 * np.mean((yv >= lo_) & (yv <= hi_))
    resid.append((yv, mu_r)); roll.append(row)
rl = pd.DataFrame(roll)
better = (rl["Deviance XGBoost"] < rl[["Deviance last 12 months", "Deviance long-run mean"]].min(axis=1)).sum()
V["ROLL_FIRST"], V["ROLL_LAST"], V["ROLL_N"] = str(ROLL[0]), str(ROLL[-1]), str(len(ROLL))
V["ROLL_WINS"] = str(int(better))
V["ROLL_WIN_PHRASE"] = (f"every one of the {len(ROLL)} years" if int(better) == len(ROLL) else f"{int(better)} of {len(ROLL)} years")
V["ROLL_DEV"] = f(rl["Deviance XGBoost"].mean(), 3); V["ROLL_DEV_LR"] = f(rl["Deviance long-run mean"].mean(), 3)
V["ROLL_DEV_PERS"] = f(rl["Deviance last 12 months"].mean(), 3)
cov = rl["80% coverage (%)"].dropna()
V["ROLL_COVER80"] = f(cov.mean(), 1); V["ROLL_COVER_MIN"] = f(cov.min(), 1); V["ROLL_COVER_MAX"] = f(cov.max(), 1)
V["ROLL_COVER_FIRST"] = rl.loc[rl["80% coverage (%)"].notna(), "Year forecast"].iloc[0]
V["ROLL_SPEAR"] = f(rl["Spearman (LGAs)"].mean(), 2); V["ROLL_HIT"] = f(rl[f"Share in top {C.TOP_K} (%)"].mean(), 1)
V["ROLL_TOT_ERR"] = f(100 * np.mean(np.abs(rl["Predicted total"] - rl["Observed total"]) / rl["Observed total"]), 1)
for c in ["Deviance XGBoost", "Deviance last 12 months", "Deviance long-run mean", "Spearman (LGAs)"]:
    rl[c] = rl[c].map(lambda v: f(v, 3))
for c in [f"Share in top {C.TOP_K} (%)", "80% coverage (%)"]:
    rl[c] = rl[c].map(lambda v: "n/a" if pd.isna(v) else f(v, 1))
table("outlook_rolling", rl, f"Rolling-origin backtest of the 12-month outlook, {ROLL[0]} to {ROLL[-1]}")

# dispersion for the final intervals: pooled out-of-sample residuals of all backtest years
k_disp = kmom(np.concatenate([r[0] for r in resid]), np.concatenate([r[1] for r in resid]))
V["NB_K"] = f(k_disp, 2)
mu_b = teb.mu.values
V["BT_COVER80"] = rl.iloc[-1]["80% coverage (%)"]

# ---------------------------------------------------------------- outlook for the next year
trf = panel[panel.y12.notna()]
fut = panel[panel.period == origin(OUT_Y)].copy()
assert len(fut) == len(lga), "no feature rows for the outlook origin"
mf = E.fit_xgb(trf[feats], trf.y12, params=params, n_estimators=n_best)[0]
(C.OUT / "models").mkdir(exist_ok=True)
mf.save_model(str(C.OUT / "models" / "xgb_outlook12.ubj"))
fut["mu"] = np.clip(mf.predict(fut[feats]), 0, None)
p_ = k_disp / (k_disp + fut.mu.values + 1e-12)
fut["lo80"] = stats.nbinom.ppf(0.10, k_disp, p_); fut["hi80"] = stats.nbinom.ppf(0.90, k_disp, p_)
fut["p_any"] = 1 - stats.nbinom.pmf(0, k_disp, p_)
out = lga[[C.LGA_ID, C.LGA_NAME, C.STATE_NAME]].merge(fut[[C.LGA_ID, "mu", "lo80", "hi80", "p_any"]], on=C.LGA_ID, how="left").fillna(0)
out["rank"] = out.mu.rank(ascending=False, method="first").astype(int)
r_ = out["rank"] / len(out); cut = np.cumsum(list(C.TIERS.values()))
out["tier"] = np.select([r_ <= cut[0], r_ <= cut[1], r_ <= cut[2]], list(C.TIERS), "Low")
out.sort_values("rank").to_csv(C.OUT / "tables" / f"outlook_{OUT_Y}_all_lgas.csv", index=False)
# National interval: LGA counts move together in bad years, so summing independent LGA intervals would be far too
# narrow. We use the empirical ratio observed/predicted national total from the rolling backtest instead.
ratios = np.array([r["Observed total"] / max(r["Predicted total"], 1) for r in roll])
V["OUT_TOTAL"] = f(out.mu.sum(), 0)
V["OUT_TOTAL_LO"] = f(out.mu.sum() * np.percentile(ratios, 10), 0); V["OUT_TOTAL_HI"] = f(out.mu.sum() * np.percentile(ratios, 90), 0)
V["ROLL_RATIO_MIN"] = f(ratios.min(), 2); V["ROLL_RATIO_MAX"] = f(ratios.max(), 2)
V["OUT_LAST_OBS"] = f(Y[:, T_obs - 12:T_obs].sum(), 0)
_a = END_P - 11
V["OUT_LAST_LABEL"] = str(END_P.year) if GAP == 0 else f"{MN[_a.month - 1]} {_a.year} to {MN[END_P.month - 1]} {END_P.year}"
V["OUT_N_LIKELY"] = str(int((out.p_any >= 0.5).sum()))
top = out.sort_values("rank").head(20)
_t5 = [f"{a} ({b})" for a, b in top[[C.LGA_NAME, C.STATE_NAME]].head(5).values]
V["OUT_TOP5"] = ", ".join(_t5[:-1]) + " and " + _t5[-1]
st = out[out.tier == "Critical"][C.STATE_NAME].value_counts()
V["OUT_CRIT_STATES"] = ", ".join(f"{s} ({n})" for s, n in st.items())
stsum = out.groupby(C.STATE_NAME).mu.sum().sort_values(ascending=False)
V["OUT_TOP_STATES"] = ", ".join(f"{s} ({v:.0f})" for s, v in stsum.head(5).items())
kach = out[(out[C.LGA_NAME].str.lower() == "kachia")]
if len(kach):
    kr = kach.iloc[0]
    V["KACHIA_MU"] = f(kr.mu, 1); V["KACHIA_RANK"] = str(int(kr["rank"])); V["KACHIA_TIER"] = kr.tier
    V["KACHIA_INT"] = f"{int(kr.lo80)} to {int(kr.hi80)}"
    ki = idx[kr[C.LGA_ID]]; yrs = pd.PeriodIndex(months[:T_obs]).year
    parts = [f"{int(Y[ki, :T_obs][yrs == yy].sum())} in {yy}" for yy in range(END_P.year - 2, END_P.year + 1)]
    if GAP: parts[-1] += f" (to {MN[END_P.month - 1]})"
    V["KACHIA_HIST"] = ", ".join(parts[:-1]) + " and " + parts[-1]
tt = top[[C.LGA_NAME, C.STATE_NAME, "mu", "lo80", "hi80", "p_any", "tier"]].copy().astype(object)
tt["mu"] = [f(v, 1) for v in tt.mu]; tt["interval"] = [f"{int(a)} to {int(b)}" for a, b in zip(top.lo80, top.hi80)]
tt["p_any"] = [f(100 * v, 0) for v in tt.p_any]
tt = tt[[C.LGA_NAME, C.STATE_NAME, "mu", "interval", "p_any", "tier"]]
tt.columns = ["LGA", "State", f"Expected incidents {OUT_Y}", "80% interval", "P(at least one) (%)", "Tier"]
table("outlook_top20", tt, f"Twenty LGAs with the highest expected fatal banditry incidents in {OUT_Y}")
obs_last = pd.Series(Y[:, T_obs - 12:T_obs].sum(1), index=lga[C.LGA_ID])
FG.outlook_map(lga, out.set_index(C.LGA_ID).loc[lga[C.LGA_ID], "tier"].values,
               out.set_index(C.LGA_ID).loc[lga[C.LGA_ID], "mu"].values, obs_last.values, OUT_Y, V["OUT_LAST_LABEL"],
               C.OUT / "figures" / "fig9_outlook_map.png")
json.dump({"values": V, "tables": TABLES}, open(C.OUT / "results.json", "w"), indent=1, ensure_ascii=False)
print("outlook done:", V["OUT_YEAR"], "expected total", V["OUT_TOTAL"], f"({V['OUT_TOTAL_LO']} to {V['OUT_TOTAL_HI']})",
      "| backtest deviance", V["BT_DEV"], "vs", V["BT_DEV_PERS"], V["BT_DEV_LR"], "| cover80", V["BT_COVER80"])
