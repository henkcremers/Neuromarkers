"""
Challenging the Search for Neuromarkers of Mental Disorders
Main simulation script

CONFIG section below controls all parameters.

Plots: split-violin figures (Bokeh HTML).
  • Violin color  = MR level  (blue / amber / pink)
  • Left half     = Logistic Regression  (solid fill)
  • Right half    = Neural Network       (diagonal-hatch, same colour)
  • White segment = median per half
  • ○ marker      = LR mean,  ◇ marker = NN mean
"""

from __future__ import annotations
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent   # project root
IMG_DIR = ROOT / "Images"
IMG_DIR.mkdir(exist_ok=True)
RES_DIR = ROOT / "Results"                # simulation result tables (.csv)
RES_DIR.mkdir(exist_ok=True)


import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from functions import (
    ci95,
    generate_rq1_dataset,
    make_diagnostics,
    make_diagnostics_net,
)

# ─────────────────────────────────────────────────────────────
# CONFIG  ← all tunable parameters live here
# ─────────────────────────────────────────────────────────────

RUN_SIMULATION = True   # False = skip the simulation and redraw the figures
                        #         from Results/results_rq1.csv and results_rq2.csv
SEED   = 1234
N_IND  = 1000    # individuals  (= number of CV distributions for violin plots)
N      = N_IND    # observations per individual
#   N = N_IND ensures both analysis levels see the same training-set size:
#   individual level trains on N obs from one person,
#   group level trains on N_IND obs across all persons at one time point.
#   ── Scaling guide ──────────────────────────────────────────────────────
#   N_IND=N=100   → ~4 min   (current)
#   N_IND=N=200   → ~12 min
#   N_IND=N=1000  → ~3 hrs   (publication quality)
N_JOBS = -1     # -1 = all CPU cores

# ── CV / NN speed knobs (also set in functions.py) ──
import functions as _fn
_fn.CV_FOLDS  = 5   # k-fold splits  (3 = fast,  5 = stable)
_fn.NN_EPOCHS = 60  # epochs/fold    (40 = fast, 60 = stable)

# ── RQ1 brain-region structure ───────────────────────────────────────────────
# N_REGIONS must be even.  Correlation vectors are generated as
# np.linspace(-R_MAX, R_MAX, N_REGIONS) — a symmetric spread with no zeros.
#
# Medium MR uses a 2/3 mixture (see functions.py): each individual independently
# keeps the canonical correlation vector (prob 2/3) or receives a fully random
# permutation (prob 1/3).  This fraction was calibrated to place Medium MR
# approximately halfway between No MR and High MR at the group level:
#   High ME  No MR ≈ 66 %,  Medium MR ≈ 59 %,  High MR ≈ 51 %  (equal ~7 % steps)
#   Low ME   No MR ≈ 90 %,  Medium MR ≈ 71 %,  High MR ≈ 51 %  (~18–20 % steps)
# Note: High MR always approaches chance (~51 %) because random permutations
# cancel at the group level.  Call calibrate_r_max() to re-tune for other N_IND.
#
# Anchor r_max values (pre-calibrated for N_REGIONS=8, N_IND=N=100):
N_REGIONS        = 8        # number of brain regions (change freely; must be even)
_R_MAX_HIGH_ME_8 = 0.34     # gives group-level No-MR CA ≈ 66 %  for n=8
_R_MAX_LOW_ME_8  = 0.53     # gives group-level No-MR CA ≈ 90 %  for n=8
# Scaling: preserves ∑ρ² = R_MAX² × n(n+1)/[3(n-1)] when N_REGIONS changes.
_ss = lambda n: n * (n + 1) / (3 * (n - 1))
R_MAX_HIGH_ME    = _R_MAX_HIGH_ME_8 * np.sqrt(_ss(8) / _ss(N_REGIONS))
R_MAX_LOW_ME     = _R_MAX_LOW_ME_8  * np.sqrt(_ss(8) / _ss(N_REGIONS))

VEC_R_S_HIGH_ME  = np.linspace(-R_MAX_HIGH_ME, R_MAX_HIGH_ME, N_REGIONS)
VEC_R_S_LOW_ME   = np.linspace(-R_MAX_LOW_ME,  R_MAX_LOW_ME,  N_REGIONS)
COR_BB           = 0.0
RQ1_VARIABLES    = ["S"] + [f"B{i}" for i in range(1, N_REGIONS + 1)]
RQ1_BRAIN_COLS   = RQ1_VARIABLES[1:]

# ── RQ2 ──
N_VAR         = 20
NET_VARIABLES = [f"B{i}" for i in range(1, N_VAR + 1)]
ERROR_MEAN    = 0.0
ERROR_SD      = 0.3
NET_COR_LOW   = 0.29
NET_COR_HIGH  = 0.31

# ── Visual ──
CA_Y_MIN    = 0.40
CA_Y_MAX    = 1.00
PLOT_WIDTH  = 460
PLOT_HEIGHT = 420

MR_COLORS = {
    "No MR":     "#2563EB",   # blue
    "Medium MR": "#D97706",   # amber
    "High MR":   "#DC2626",   # red
}
MR_X_POS  = {"No MR": 1.0, "Medium MR": 2.0, "High MR": 3.0}
HALF_WIDTH = 0.38             # half-width of each violin


# ─────────────────────────────────────────────────────────────
# RQ1
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# OPTIONAL CALIBRATION UTILITY
# ─────────────────────────────────────────────────────────────

def calibrate_r_max(
    target_ca: float,
    n_regions: int = N_REGIONS,
    n_ind_cal: int = 40,
    n_cal: int = 40,
    n_reps: int = 15,
    tol: float = 0.005,
) -> float:
    """
    Find r_max for np.linspace(-r_max, r_max, n_regions) such that
    the group-level LR accuracy under No MR ≈ target_ca.

    Uses 15-step bisection with fast LR-only simulations (~1–2 min).

    Usage:
        from simulation import calibrate_r_max
        R_MAX_HIGH_ME = calibrate_r_max(0.66)
        R_MAX_LOW_ME  = calibrate_r_max(0.90)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score

    var_names  = ["S"] + [f"B{i}" for i in range(1, n_regions + 1)]
    brain_cols = var_names[1:]

    def _ca_for_r(r_max: float) -> float:
        vec = np.linspace(-r_max, r_max, n_regions)
        all_ca: list = []
        for _ in range(n_reps):
            df = generate_rq1_dataset(
                n_ind_cal, n_cal, vec, 0.0, var_names, "low", N_JOBS
            )
            for t in sorted(df["t"].unique()):
                grp = df[df["t"] == t]
                X, y = grp[brain_cols].values, grp["D"].values.astype(int)
                if len(np.unique(y)) < 2:
                    continue
                skf = StratifiedKFold(n_splits=2, shuffle=True)
                fold_cas = []
                for tr_idx, te_idx in skf.split(X, y):
                    clf = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=1)
                    clf.fit(X[tr_idx], y[tr_idx])
                    fold_cas.append(accuracy_score(y[te_idx], clf.predict(X[te_idx])))
                all_ca.append(float(np.mean(fold_cas)))
        return float(np.mean(all_ca)) if all_ca else 0.5

    lo, hi = 0.05, 0.95
    for _ in range(15):
        mid = (lo + hi) / 2
        ca  = _ca_for_r(mid)
        print(f"    r_max={mid:.3f} → CA={ca:.3f}  (target={target_ca:.2f})", flush=True)
        if abs(ca - target_ca) < tol:
            return mid
        if ca < target_ca:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2



# ═════════════════════════════════════════════════════════════
# SECTION 1 — SIMULATION  →  pandas DataFrames (long format)
# ═════════════════════════════════════════════════════════════

def run_simulation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run RQ1 and RQ2 and return the results as two long-format DataFrames.

    df_rq1 columns: ca, dataset, level, msmt_error, classifier
    df_rq2 columns: ca, dataset, level, predictor, classifier
    """
    np.random.seed(SEED)

    print("=== RQ1 ===")
    rq1_results: dict = {}

    for me_label, cor_bs in [("High ME", VEC_R_S_HIGH_ME), ("Low ME", VEC_R_S_LOW_ME)]:
        for mr_level in ["high", "low", "medium"]:
            tag = f"{mr_level}_{me_label.replace(' ', '_')}"
            print(f"  [{tag}] generating …", flush=True)
            df = generate_rq1_dataset(
                N_ind=N_IND, N=N, cor_bs=cor_bs, cor_bb=COR_BB,
                var_names=RQ1_VARIABLES, mr_level=mr_level, n_jobs=N_JOBS,
            )
            print(f"  [{tag}] diagnostics …", flush=True)
            rq1_results[tag] = {
                "individual": make_diagnostics(df, RQ1_BRAIN_COLS, "individual", N_JOBS),
                "time":       make_diagnostics(df, RQ1_BRAIN_COLS, "time",       N_JOBS),
            }

    print("RQ1 done.\n")

    # ─────────────────────────────────────────────────────────────
    # RQ2
    # ─────────────────────────────────────────────────────────────

    print("=== RQ2 ===")
    net_cor = np.random.uniform(NET_COR_LOW, NET_COR_HIGH, N_IND)
    rq2_results: dict = {}

    for mr_level in ["low", "medium", "high"]:
        print(f"  [{mr_level} MR] network diagnostics …", flush=True)
        rq2_results[mr_level] = make_diagnostics_net(
            N_ind=N_IND, N=N, n_var=N_VAR,
            net_cor=net_cor, var_names=NET_VARIABLES,
            error_mean=ERROR_MEAN, error_sd=ERROR_SD,
            mr_level=mr_level, n_jobs=N_JOBS,
        )

    print("RQ2 done.\n")

    # ─────────────────────────────────────────────────────────────
    # BUILD LONG-FORMAT DATA (for violin distributions)
    # ─────────────────────────────────────────────────────────────

    MR_LABEL = {"high": "High MR", "low": "No MR", "medium": "Medium MR"}

    # ── RQ1 long ──
    rows_rq1: list = []
    for me_label in ["High ME", "Low ME"]:
        me_key = me_label.replace(" ", "_")
        for mr_level in ["high", "low", "medium"]:
            r = rq1_results[f"{mr_level}_{me_key}"]
            for analysis, lkey in [("individual", "individ"), ("time", "msmt")]:
                for clf, ckey in [("LR", "lr"), ("NN", "nn")]:
                    for val in r[analysis][f"ca_{ckey}_{lkey}"]:
                        rows_rq1.append({
                            "ca":         float(val),
                            "dataset":    MR_LABEL[mr_level],
                            "level":      "Individual" if analysis == "individual" else "Group",
                            "msmt_error": me_label,
                            "classifier": clf,
                        })

    df_rq1 = pd.DataFrame(rows_rq1)

    # ── RQ2 long ──
    rows_rq2: list = []
    for mr_level in ["high", "low", "medium"]:
        r = rq2_results[mr_level]
        for analysis, lkey in [("individual", "id"), ("time", "t")]:
            for predictor, pkey in [("Region", "reg"), ("Network", "net")]:
                for clf, ckey in [("LR", "lr"), ("NN", "nn")]:
                    for val in r[f"ca_{pkey}_{ckey}_{lkey}"]:
                        rows_rq2.append({
                            "ca":         float(val),
                            "dataset":    MR_LABEL[mr_level],
                            "level":      "Individual" if analysis == "individual" else "Group",
                            "predictor":  predictor,
                            "classifier": clf,
                        })

    df_rq2 = pd.DataFrame(rows_rq2)

    return df_rq1, df_rq2


# ═════════════════════════════════════════════════════════════
# SECTION 2 — FIGURES  (use only the DataFrames, never the simulation)
# ═════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
# VIOLIN PLOT HELPERS
# ─────────────────────────────────────────────────────────────

def _kde_shape(data: np.ndarray, n_pts: int = 256):
    """Return (y_grid, normalised_density) for violin body."""
    arr = np.asarray(data, dtype=float)
    if len(arr) < 4 or arr.std() < 1e-7:
        m = float(arr.mean())
        return np.array([m - 0.01, m, m + 0.01]), np.array([0.05, 1.0, 0.05])
    kde = gaussian_kde(arr, bw_method="scott")
    pad = 0.015 * max(arr.ptp(), 0.02)
    y_grid = np.linspace(arr.min() - pad, arr.max() + pad, n_pts)
    dens = kde(y_grid)
    return y_grid, dens / dens.max()


def _add_split_violin(p, lr_vals, nn_vals, xc, hw, color):
    """
    Draw one split violin at x = xc.

    Left half  (x < xc) : LR — solid fill, full alpha
    Right half (x > xc) : NN — same colour, diagonal-hatch, lighter alpha
    White horizontal segment = median for each half
    ○ = LR mean  (white fill, coloured border)
    ◇ = NN mean  (white fill, coloured border)
    """
    lr_vals = np.asarray(lr_vals, dtype=float)
    nn_vals = np.asarray(nn_vals, dtype=float)

    # ── LR: left polygon ──────────────────────────────────────
    yg, dg = _kde_shape(lr_vals)
    # Polygon: up the centre (x=xc), then back down the left edge
    xs = np.concatenate([[xc] * len(yg), (xc - dg * hw)[::-1]])
    ys = np.concatenate([yg, yg[::-1]])
    p.patch(xs, ys, fill_color=color, fill_alpha=0.88,
            line_color="white", line_width=0.8)

    # ── NN: right polygon (hatched) ───────────────────────────
    yg, dg = _kde_shape(nn_vals)
    # Polygon: up the right edge, then back down the centre
    xs = np.concatenate([(xc + dg * hw), [xc] * len(yg)])
    ys = np.concatenate([yg, yg[::-1]])
    p.patch(xs, ys, fill_color=color, fill_alpha=0.35,
            line_color="white", line_width=0.8,
            hatch_pattern="/", hatch_scale=6,
            hatch_color=color, hatch_alpha=0.9, hatch_weight=1.2)

    # ── Median lines ──────────────────────────────────────────
    m_lr = float(np.median(lr_vals))
    m_nn = float(np.median(nn_vals))
    p.segment(x0=[xc - hw * 0.55], y0=[m_lr], x1=[xc],           y1=[m_lr],
              line_color="white", line_width=2.5)
    p.segment(x0=[xc],             y0=[m_nn], x1=[xc + hw * 0.55], y1=[m_nn],
              line_color="white", line_width=2.5)

    # ── Mean markers  (○ = LR,  ◇ = NN) ─────────────────────
    p.scatter([xc - hw * 0.22], [float(lr_vals.mean())],
              marker="circle",  size=7,  fill_color="white", line_color=color, line_width=1.5)
    p.scatter([xc + hw * 0.22], [float(nn_vals.mean())],
              marker="diamond", size=10, fill_color="white", line_color=color, line_width=1.5)


def _make_violin_panel(
    title: str,
    df_sub: pd.DataFrame,          # long-format: ca, dataset, classifier
    y_min: float = CA_Y_MIN,
    y_max: float = CA_Y_MAX,
    show_legend: bool = True,
    y_label: str = "Classification Accuracy",
) -> "figure":
    """One violin panel with three split violins (one per MR level)."""
    from bokeh.models import FixedTicker, Legend, LegendItem, Span, Title
    from bokeh.plotting import figure

    p = figure(width=PLOT_WIDTH, height=PLOT_HEIGHT, toolbar_location=None)
    p.add_layout(Title(text=title, text_font_size="12pt", text_font_style="bold"), "above")

    # Chance-level reference line
    p.add_layout(Span(location=0.5, dimension="width",
                      line_dash="dashed", line_color="#9CA3AF", line_width=1.2))

    for mr, color in MR_COLORS.items():
        xc = MR_X_POS[mr]
        lr_data = df_sub[(df_sub["dataset"] == mr) & (df_sub["classifier"] == "LR")]["ca"].values
        nn_data = df_sub[(df_sub["dataset"] == mr) & (df_sub["classifier"] == "NN")]["ca"].values
        if len(lr_data) >= 4 and len(nn_data) >= 4:
            _add_split_violin(p, lr_data, nn_data, xc, HALF_WIDTH, color)

    # ── Axes ─────────────────────────────────────────────────
    p.x_range.start, p.x_range.end = 0.45, 3.55
    p.y_range.start, p.y_range.end = y_min, y_max
    p.xaxis.ticker = FixedTicker(ticks=[1.0, 2.0, 3.0])
    p.xaxis.major_label_overrides = {1.0: "No MR", 2.0: "Medium MR", 3.0: "High MR"}
    p.xaxis.major_label_orientation = 0.45
    p.xaxis.major_label_text_font_size = "10pt"
    p.yaxis.axis_label = y_label
    p.yaxis.axis_label_text_font_size = "10pt"
    p.xaxis.axis_label_text_font_style = "normal"
    p.yaxis.axis_label_text_font_style = "normal"
    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = "#E5E7EB"
    p.background_fill_color = "#F9FAFB"
    p.outline_line_color = "#D1D5DB"

    # ── Legend ────────────────────────────────────────────────
    if show_legend:
        # Colour legend (MR level)
        color_items = []
        for mr, color in MR_COLORS.items():
            r = p.rect(x=[0], y=[-999], width=0.001, height=0.001,
                       fill_color=color, line_color=None, fill_alpha=0.88)
            color_items.append(LegendItem(label=mr, renderers=[r]))

        # Style legend (LR vs NN)
        r_lr = p.patch([0, 0], [-999, -999],
                       fill_color="#6B7280", fill_alpha=0.88, line_color=None)
        r_nn = p.patch([0, 0], [-999, -999],
                       fill_color="#6B7280", fill_alpha=0.35,
                       line_color=None,
                       hatch_pattern="/", hatch_scale=6,
                       hatch_color="#6B7280", hatch_alpha=0.9)
        r_circ = p.scatter([0], [-999], marker="circle",  size=7,
                           fill_color="white", line_color="#6B7280", line_width=1.5)
        r_diam = p.scatter([0], [-999], marker="diamond", size=10,
                           fill_color="white", line_color="#6B7280", line_width=1.5)

        style_items = [
            LegendItem(label="LR  (solid, ○ = mean)",   renderers=[r_lr,  r_circ]),
            LegendItem(label="NN  (hatched, ◇ = mean)", renderers=[r_nn,  r_diam]),
        ]

        leg = Legend(
            items=color_items + style_items,
            location="top_right",
            label_text_font_size="8pt",
            spacing=4,
            padding=8,
            border_line_color="#D1D5DB",
            background_fill_alpha=0.92,
        )
        p.add_layout(leg)
        p.legend.click_policy = "hide"

    return p


def _build_grid(df_long, facet_col, facet_vals, row_vals=("Individual", "Group"),
                row_col="level", extra_label=""):
    """
    Build a 2-row × len(facet_vals)-column gridplot.
    Rows = analysis level (Individual / Group).
    Columns = facet_vals (e.g. High ME / Low ME, or Region / Network).
    """
    from bokeh.layouts import gridplot

    grid = []
    for row_i, analysis in enumerate(row_vals):
        row_panels = []
        for col_i, fval in enumerate(facet_vals):
            sub = df_long[
                (df_long[row_col] == analysis) &
                (df_long[facet_col] == fval)
            ]
            show_leg = (row_i == 0 and col_i == 0)
            title = f"{analysis} level  |  {fval}{extra_label}"
            row_panels.append(
                _make_violin_panel(title, sub, show_legend=show_leg)
            )
        grid.append(row_panels)

    return gridplot(grid, toolbar_location=None)



def make_figures(df_rq1: pd.DataFrame, df_rq2: pd.DataFrame) -> None:
    """Create the RQ1 and RQ2 violin figures from the result DataFrames."""
    from bokeh.plotting import output_file, save

    # ─────────────────────────────────────────────────────────────
    # FIGURE 1 — RQ1: Individual & Group × High ME / Low ME
    # ─────────────────────────────────────────────────────────────

    layout_rq1 = _build_grid(
        df_rq1,
        facet_col="msmt_error",
        facet_vals=["High ME", "Low ME"],
        row_col="level",
    )
    output_file(str(IMG_DIR / "ca_plot.html"), title="CA — RQ1  (LR vs NN, split violins)")
    save(layout_rq1)
    print("Saved: ca_plot.html")

    # ─────────────────────────────────────────────────────────────
    # FIGURE 2 — RQ2: Individual & Group × Region / Network
    # ─────────────────────────────────────────────────────────────

    layout_rq2 = _build_grid(
        df_rq2,
        facet_col="predictor",
        facet_vals=["Region", "Network"],
        row_col="level",
    )
    output_file(str(IMG_DIR / "ca_net_plot.html"), title="CA — RQ2 Networks  (LR vs NN, split violins)")
    save(layout_rq2)
    print("Saved: ca_net_plot.html")

    # ── Optional PNG export ───────────────────────────────────────
    try:
        import chromedriver_binary  # puts chromedriver on PATH automatically  # noqa: F401
        from bokeh.io import export_png
        export_png(layout_rq1, filename=str(IMG_DIR / "ca_plot.png"))
        export_png(layout_rq2, filename=str(IMG_DIR / "ca_net_plot.png"))
        print("Saved: ca_plot.png, ca_net_plot.png")
    except Exception as e:
        print(f"PNG export skipped ({e}). Run: pip install selenium chromedriver-binary-auto")


# ═════════════════════════════════════════════════════════════
# MAIN
#   RUN_SIMULATION = True  → run the simulation, store the DataFrames
#                            as CSV in Results/, then make the figures.
#   RUN_SIMULATION = False → load the stored CSVs and only (re)make
#                            the figures — no simulation needed.
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if RUN_SIMULATION:
        df_rq1, df_rq2 = run_simulation()
        df_rq1.to_csv(RES_DIR / "results_rq1.csv", index=False)
        df_rq2.to_csv(RES_DIR / "results_rq2.csv", index=False)
        print("Saved: results_rq1.csv, results_rq2.csv")
    else:
        df_rq1 = pd.read_csv(RES_DIR / "results_rq1.csv")
        df_rq2 = pd.read_csv(RES_DIR / "results_rq2.csv")
        print("Loaded: results_rq1.csv, results_rq2.csv")

    make_figures(df_rq1, df_rq2)
    print("\nAll done.")
