"""Publication figures (300 dpi PNG, one file per figure, as JEAS requires)."""
import numpy as np
import pandas as pd
import config as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import ListedColormap

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
INK, MUTED, ACCENT = "#222222", "#7a7a7a", "#b2182b"


def _save(fig, path):
    fig.savefig(path); plt.close(fig)


def framework(path, V=None):
    V = V or {}; g = lambda k, d: V.get(k, d)
    fig, ax = plt.subplots(figsize=(7.2, 4.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 64)
    def box(x, y, w, h, title, body, fc="#f4f4f4"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=INK, lw=0.8))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.5, weight="bold")
        ax.text(x + w / 2, y + h - 6.3, body, ha="center", va="top", fontsize=7.2, color="#333333", linespacing=1.35)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK))
    box(1, 44, 30, 18, "1. Data", f"Nigeria Watch fatal incidents,\nJan 2013 to {g('DATA_END', '')[:3]} {g('DATA_END', '')[-4:]} ({g('N_PERIOD', '')})\nOCHA LGA boundaries (774)")
    box(35, 44, 30, 18, "2. Banditry label", "Title and description rules\nJihadist and security-led\nincidents removed; hand check")
    box(69, 44, 30, 18, "3. LGA-month panel", "LGA name matching, counts\nper LGA-month; features from\nmonth t-1 only")
    box(69, 20, 30, 18, "4. Exploration", "Moran's I and LISA hotspots\nSTL seasonality, Ljung-Box\nState risk tiers (K-Means)")
    box(35, 20, 30, 18, "5. Forecasting", f"Train 2014 to {g('TRAIN_END_Y', '')}, tune {g('VALID_Y', '')}\ntest {g('TEST_Y1', '')} to {g('DATA_END', '')[:3]} {g('DATA_END', '')[-4:]}\nbaselines, count regressions,\nrandom forest, XGBoost", fc="#fbe9e7")
    box(1, 20, 30, 18, "6. Explanation", "TreeSHAP global and local\nDependence plots\nStability across folds", fc="#fbe9e7")
    box(18, 1, 64, 14, "7. Decision support", "LGA risk tiers, monthly surge alerts and a 12-month LGA outlook;\ncompact model exported to C for edge gateways (see Fig. 1)")
    arrow(31, 53, 35, 53); arrow(65, 53, 69, 53); arrow(84, 44, 84, 38); arrow(69, 29, 65, 29); arrow(35, 29, 31, 29)
    arrow(50, 20, 50, 15); arrow(16, 20, 30, 15)
    _save(fig, path)


def temporal(monthly, stl, path):
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=False, gridspec_kw={"height_ratios": [2, 1.2]})
    ax = axs[0]
    ax.plot(monthly.index.to_timestamp(), monthly.values, color=MUTED, lw=0.8, label="Monthly events")
    ax.plot(monthly.index.to_timestamp(), stl.trend, color=ACCENT, lw=1.6, label="STL trend")
    ax.set_ylabel("Banditry events"); ax.legend(frameon=False, loc="upper left"); ax.set_title("(a) National monthly series", loc="left", fontsize=9)
    seas = pd.Series(stl.seasonal, index=monthly.index).groupby(monthly.index.month).mean()
    ax = axs[1]
    cols = [ACCENT if m in (11, 12, 1, 2, 3) else "#bdbdbd" for m in seas.index]
    ax.bar(seas.index, seas.values, color=cols, width=0.7)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_ylabel("Seasonal effect"); ax.set_title("(b) Mean STL seasonal component by month (dry season shaded red)", loc="left", fontsize=9)
    fig.tight_layout(); _save(fig, path)


def lga_maps(lga, totals, lisa_cat, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    g = lga.assign(v=np.log1p(totals.reindex(lga.iloc[:, 0]).fillna(0).values))
    g.plot(column="v", cmap="Reds", lw=0.1, edgecolor="#999999", ax=axs[0], legend=True,
           legend_kwds={"label": "log(1 + events)", "shrink": 0.6})
    axs[0].set_title(f"(a) Banditry events per LGA, 2013 to {C.END[:4]}", fontsize=9, loc="left")
    cmap = ListedColormap(["#f0f0f0", ACCENT, "#fdae61", "#abd9e9", "#2c7bb6"])
    cats = ["Not significant", "High-High", "High-Low", "Low-High", "Low-Low"]
    g2 = lga.assign(c=pd.Categorical(lisa_cat, categories=cats))
    g2.plot(column="c", cmap=cmap, lw=0.1, edgecolor="#999999", ax=axs[1], legend=True,
            legend_kwds={"loc": "lower right", "fontsize": 6.5, "frameon": False})
    axs[1].set_title("(b) Local Moran's I clusters (p < 0.05)", fontsize=9, loc="left")
    for a in axs: a.axis("off")
    fig.tight_layout(); _save(fig, path)


def shap_summary(shap_values, X, path):
    import shap
    plt.figure(figsize=(7.2, 4.8))
    shap.summary_plot(shap_values, X, show=False, max_display=15, plot_size=None, color_bar_label="Feature value")
    plt.xlabel("SHAP value (effect on log of expected monthly events)")
    _save(plt.gcf(), path)


def shap_dependence(shap_values, X, feats, path):
    fig, axs = plt.subplots(1, len(feats), figsize=(7.2, 2.6))
    for ax, f in zip(np.atleast_1d(axs), feats):
        i = list(X.columns).index(f)
        ax.scatter(X[f], shap_values[:, i], s=3, alpha=0.35, color=ACCENT, lw=0)
        ax.axhline(0, color=INK, lw=0.5); ax.set_xlabel(f); ax.set_ylabel("SHAP value")
    fig.tight_layout(); _save(fig, path)


def risk_maps(lga, pred_tier, obs, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    cats = ["Critical", "High", "Monitoring", "Low"]
    cmap = ListedColormap([ACCENT, "#ef8a62", "#fddbc7", "#f7f7f7"])
    lga.assign(t=pd.Categorical(pred_tier, categories=cats)).plot(
        column="t", cmap=cmap, lw=0.1, edgecolor="#999999", ax=axs[0], legend=True,
        legend_kwds={"loc": "lower right", "fontsize": 6.5, "frameon": False})
    axs[0].set_title(f"(a) Forecast risk tier, {C.END[:4]}", fontsize=9, loc="left")
    lga.assign(v=np.log1p(obs)).plot(column="v", cmap="Reds", lw=0.1, edgecolor="#999999", ax=axs[1],
                                     legend=True, legend_kwds={"label": "log(1 + events)", "shrink": 0.6})
    axs[1].set_title(f"(b) Observed events, {C.END[:4]}", fontsize=9, loc="left")
    for a in axs: a.axis("off")
    fig.tight_layout(); _save(fig, path)


def pr_curves(curves, base_rate, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    styles = {"XGBoost": (ACCENT, "-"), "Seasonal naive": ("#4d4d4d", "--"), "Persistence": ("#999999", ":")}
    for name, (r, p, ap) in curves.items():
        c, ls = styles.get(name, ("#666666", "-"))
        ax.plot(r, p, color=c, ls=ls, lw=1.4, label=f"{name} (AP = {ap:.2f})")
    ax.axhline(base_rate, color=MUTED, lw=0.6); ax.text(0.98, base_rate + 0.01, "base rate", ha="right", fontsize=7, color=MUTED)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5)
    _save(fig, path)


def outlook_map(lga, tier, mu, obs_last, out_year, obs_label, path):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    cats = ["Critical", "High", "Monitoring", "Low"]
    cmap = ListedColormap([ACCENT, "#ef8a62", "#fddbc7", "#f7f7f7"])
    lga.assign(t=pd.Categorical(tier, categories=cats)).plot(
        column="t", cmap=cmap, lw=0.1, edgecolor="#999999", ax=axs[0], legend=True,
        legend_kwds={"loc": "lower right", "fontsize": 6.5, "frameon": False})
    axs[0].set_title(f"(a) Outlook tier, {out_year}", fontsize=9, loc="left")
    vmax = max(np.log1p(mu).max(), np.log1p(obs_last).max())
    lga.assign(v=np.log1p(obs_last)).plot(column="v", cmap="Reds", vmin=0, vmax=vmax, lw=0.1, edgecolor="#999999",
                                          ax=axs[1], legend=True, legend_kwds={"label": "log(1 + incidents)", "shrink": 0.6})
    axs[1].set_title(f"(b) Observed incidents, {obs_label}", fontsize=9, loc="left")
    for a in axs: a.axis("off")
    fig.tight_layout(); _save(fig, path)


def tradeoff(cm, path):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    xcol = "Cortex-M4 flash (KB)" if "Cortex-M4 flash (KB)" in cm else "C source (KB)"
    for d, mk in [(2, "s"), (3, "o"), (5, "^")]:
        s = cm[cm.Depth == d]
        if len(s):
            ax.plot(s[xcol], s["Test deviance"], marker=mk, color={2: "#4d4d4d", 3: ACCENT, 5: "#2c7bb6"}[d], lw=1, label=f"depth {d}" + (" (tuned)" if d == 5 else ""))
            for _, r in s.iterrows():
                ax.annotate(f"{int(r.Trees)}", (r[xcol], r["Test deviance"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel(xcol + " (log scale)")
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100])); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FormatStrFormatter("%g")); ax.set_ylabel("Test Poisson deviance")
    ax.legend(frameon=False, fontsize=7.5, title="trees labelled", title_fontsize=7)
    _save(fig, path)


def architecture(path, flash_kb="45.3", insn="2,864"):
    fig, ax = plt.subplots(figsize=(7.4, 5.4)); ax.axis("off"); ax.set_xlim(-2, 101.5); ax.set_ylim(-0.5, 71)
    A, B, C, W = 7, 39, 71, 25
    def layer(y, name, fc):
        ax.add_patch(FancyBboxPatch((-1, y), 101, 16, boxstyle="round,pad=0.2,rounding_size=1", fc=fc, ec="#bbbbbb", lw=0.6))
        ax.text(1.6, y + 8, name, fontsize=6.6, weight="bold", va="center", ha="center", rotation=90, color="#444444")
    def box(x, ly, title, body, fc="white", tested=True):
        y, h = ly + 1.8, 12.4
        ax.add_patch(FancyBboxPatch((x, y), W, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec=INK,
                                    lw=0.9 if tested else 0.8, ls="-" if tested else (0, (3, 2))))
        ax.text(x + W / 2, y + h - 1.3, title, ha="center", va="top", fontsize=7.0, weight="bold")
        ax.text(x + W / 2, y + h - 4.5, body, ha="center", va="top", fontsize=5.9, color="#333333", linespacing=1.3)
    def arrow(pts, txt=None, color=INK, tx=None, ty=None, ha="left"):
        for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
            ax.plot([x1, x2], [y1, y2], color=color, lw=0.8)
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color))
        if txt: ax.text(tx, ty, txt, fontsize=5.8, color=color, va="center", ha=ha)
    layer(54, "CLOUD\n(national)", "#eef3f8"); layer(36, "FOG\n(state centre)", "#f6f6f6")
    layer(18, "EDGE\n(LGA gateway)", "#fbe9e7"); layer(0, "SENSING AND\nREPORTING", "#f3f7ee")
    box(A, 54, "Model registry", f"compact model exported to C\n({flash_kb} KB flash, Cortex-M4 build)\nsigned updates: proposed")
    box(B, 54, "Training and outlook", "monthly Poisson XGBoost refit\n12-month LGA outlook\nexplanation stability checks")
    box(C, 54, "Data fusion", "Nigeria Watch incident feed\n(ACLED when available)\nLGA name matching, labels")
    box(B, 36, "State dashboard", "risk tiers, surge probabilities,\nSHAP reasons for each LGA", tested=False)
    box(C, 36, "Human review", "analysts check with traditional\nrulers, vigilantes, LGA officials;\nonly verified warnings go out", fc="#fffbe6", tested=False)
    box(A, 18, "Feature update", "lags, neighbour and state\nactivity, calendar flags\n(data up to month t-1)")
    box(B, 18, "Edge inference", f"compact C model: about {insn}\ninstructions per LGA forecast\n(emulated Cortex-M4)")
    box(C, 18, "Alert encoder", "SMS: 160 GSM-7 characters\nLoRa: 6-byte payload\n(51-byte limit, DR0 to DR2)")
    box(A, 0, "Community reports", "feature phones via\nUSSD or SMS short code", tested=False)
    box(B, 0, "Field relays", "vigilante and CJTF radio;\nLoRa nodes (optional, future)", tested=False)
    box(C, 0, "Media monitoring", "newspaper reports\n(Nigeria Watch coding)")
    arrow([(A + 12.5, 14.4), (A + 12.5, 19.6)], "reports", tx=A + 13.3, ty=17)
    arrow([(B + 6, 14.4), (A + 20, 19.6)])
    arrow([(A + W + 0.4, 26), (B - 0.4, 26)]); arrow([(B + W + 0.4, 26), (C - 0.4, 26)])
    arrow([(B + 12.5, 32.4), (B + 12.5, 37.6)], "forecasts", tx=B + 13.3, ty=35)
    arrow([(C + 12.5, 32.4), (C + 12.5, 37.6)], "alerts", tx=C + 13.3, ty=35)
    arrow([(B + 12.5, 50.4), (B + 12.5, 55.6)], "aggregates", tx=B + 13.3, ty=53)
    arrow([(C - 0.4, 62), (B + W + 0.4, 62)]); arrow([(B - 0.4, 62), (A + W + 0.4, 62)])
    arrow([(C + W + 0.3, 8), (98.6, 8), (98.6, 62), (C + W + 0.3, 62)], None, color="#2c7bb6")
    ax.text(100.0, 44, "incident records", fontsize=5.8, color="#2c7bb6", rotation=90, va="center", ha="center")
    arrow([(A + 12.5, 55.6), (A + 12.5, 35.2), (B + 5, 35.2), (B + 5, 32.4)], "model update", color=ACCENT, tx=A + 13.3, ty=44)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.0, ls="-", label="implemented and tested offline in this study"),
                       Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 2)), label="proposed design, not built or deployed")],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6.5)
    _save(fig, path)


def calibration(cal, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 0.6], [0, 0.6], ls="--", lw=0.8, color="#999999", label="Perfect calibration")
    ax.plot(cal.p, cal.o, marker="o", color=ACCENT, lw=1.2, label="XGBoost surge probability")
    for _, r in cal.iterrows():
        ax.annotate(f"n={int(r.n)}", (r.p, r.o), textcoords="offset points", xytext=(4, -9), fontsize=6, color="#555555")
    ax.set_xlabel("Mean forecast probability"); ax.set_ylabel("Observed surge frequency")
    ax.set_xlim(0, max(0.6, cal.p.max() + 0.05)); ax.set_ylim(0, max(0.6, cal.o.max() + 0.05))
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _save(fig, path)
