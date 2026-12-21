"""KD prediction model: L1-penalized multinomial logistic regression pipeline.

Produces Figure 2 (model performance and feature stability) and Figure 3a-3b
(final coefficients and t-SNE). See README.md for the full script-to-figure map.

Steps, in the order main() runs them:
  1. LASSO coefficient trajectory over a range of C.
  2. C sweep scored by macro F1; the selected C is used for everything after.
  3. RUNS repeats of a stratified 80/20 split: pooled ROC, calibration,
     averaged confusion matrix, and per-marker selection frequency.
  4. Final model fitted on all samples, with the classification threshold set
     at Youden's index on those same samples.
  5. Coefficient plot, selection-frequency plot, t-SNE, and bar-chart grids and
     heatmaps for two marker sets: every contributing marker, and the top TOPN.
  6. The fitted model, scaler, feature names and threshold are written as
     .joblib files for the two clinical_predict scripts to load.

Reproduces the published values (AUC 0.918, accuracy 0.861, threshold 0.4891,
C = 0.1, N = 114) to the reported precision.

Note: the train/test splits, the final model (random_state=42) and t-SNE are
seeded, but the saga solver inside the 100-iteration validation loop is not.
Selection frequencies of borderline markers and pooled metrics beyond the
reported precision can therefore differ slightly between runs; the final model
and its threshold are unaffected.
"""
import sys, warnings, time, math
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import matplotlib.gridspec as gridspec
from scipy.stats import f_oneway, ttest_ind

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, RobustScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_auc_score, roc_curve, auc, brier_score_loss, silhouette_score
)
from sklearn.calibration import calibration_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.manifold import TSNE

# --------------------------- CONFIG ---------------------------
LABEL_COL   = "Group"
RUNS        = 100
TEST_SIZE   = 0.2
SEED        = 42

# === marker counts ===
TOPN        = 5  # second set of grid/heatmap plots shows this many markers

# === figure layout and colours ===
BAR_WIDTH           = 0.6
ENABLE_SPLIT_Y_AXIS = True
GRID_COLS           = 4     # panels per row in the bar-chart grid
GROUP_COLORS = {
    "KD": "#D62728",
    "C": "#1F77B4",
    "A": "#2A9D8F",
    "MIS-C": "#FF7F0E", "COVID-19": "#2A9D8F", "FC": "#FFA500"
}

# === plot settings ===
PLOT_CONFIG = {
    "trajectory": {"figsize": (14, 8), "title": "Variable Trajectory (LASSO Path)", "xlabel": "Log10(C)", "ylabel": "Coefficient Value"},
    "cv": {"figsize": (10, 6), "title": "LASSO Cross-Validation Plot", "xlabel": "Log(Lambda)", "ylabel": "Misclassification Error"},
    "separation": {"figsize": (8, 6), "title": "Probability Separation (Pooled)", "ylabel": "Predicted Risk Score"},
    "calibration": {"figsize": (7, 9), "title": "Calibration Plot (Pooled)", "xlabel": "Predicted Probability", "ylabel": "Fraction of Positives", "hist_title": "Distribution of Predicted Probabilities"},
    "roc": {"figsize": (6, 6), "title_prefix": "ROC Curve", "xlabel": "False Positive Rate (1 - Specificity)", "ylabel": "True Positive Rate (Sensitivity)"},
    "cm": {"figsize": (6, 5), "title_prefix": "Average Confusion Matrix", "xlabel": "Predicted Label", "ylabel": "True Label"},
    
    "frequency": {"figsize": (10, 10), "title": "Marker Selection Frequency (Validation)", "xlabel": "Selection Frequency (0.0 - 1.0)"},
    "coef": {"figsize": (10, 10), "title": "Final Model Coefficients (All Contributing)", "xlabel": "Coefficient Value"},
    
    "tsne": {"figsize": (7, 6), "title_template": "t-SNE All Contrib (K={K}), P={P}", "xlabel": "t-SNE Dimension 1", "ylabel": "t-SNE Dimension 2"},
    "grid": {"subplot_size": (4, 4), "ylabel": "Intensity "},
    "heatmap": {"figsize": (12, 12), "title": "Selected Marker Heatmap (Z-Score)"}
}

# === C sweep ===
C_SWEEP              = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
C_SWEEP_TRIALS       = 20
C_PRIMARY_METRIC     = "f1_macro"

# === t-SNE sweep ===
SWEEP_K_LIST        = (5, 10, 15, 20, 30)
SWEEP_PERPLEXITIES  = (30, 40, 50)
TSNE_LEARNING_RATE  = 200.0
TSNE_NITER          = 1500
TSNE_RANDOM_STATE   = 42

# file I/O
IN_PATH = Path(r"data/2025KD predction model.xlsx")
OUTDIR  = Path("output") / "20260430"

# --------------------------------------------------------------

# ---------- Basic Helpers ----------
def now_ts(): return time.strftime("%Y%m%d-%H%M%S")
def with_ts(path: Path, ts: str) -> Path: return path.with_name(f"{path.stem}_{ts}{path.suffix}")
def ensure_outdir(d: Path): d.mkdir(parents=True, exist_ok=True); return d

def safe_savefig(path: Path, dpi=300):
    try: plt.savefig(path, dpi=dpi, bbox_inches='tight')
    except: time.sleep(0.5); plt.savefig(path, dpi=dpi, bbox_inches='tight')

def safe_to_csv(df: pd.DataFrame, path: Path, include_index=False):
    try: df.to_csv(path, index=include_index)
    except: time.sleep(0.5); df.to_csv(path, index=include_index)

def load_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv": return pd.read_csv(path)
    elif ext in [".xlsx", ".xls"]: return pd.read_excel(path, engine="openpyxl")
    raise ValueError(f"Unknown file: {ext}")

def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

def split_xy(df: pd.DataFrame, label_col: str):
    y = df[label_col].astype(str).values
    X = df.drop(columns=[label_col]).select_dtypes(include=[np.number]).fillna(0.0)
    return X, y, X.columns.tolist()

# ---------- Metrics Helpers ----------
def safe_auc_binary(y_true, proba, pos_label):
    y_true = np.asarray(y_true); proba = np.asarray(proba, dtype=float)
    if np.unique(y_true).size < 2 or np.unique(proba).size == 1: return np.nan
    return roc_auc_score((y_true == pos_label).astype(int), proba)

def safe_auc_multiclass_ovr(y_true, proba, classes):
    y_true = np.asarray(y_true)
    present = np.isin(classes, np.unique(y_true))
    if present.sum() < 2: return np.nan
    return roc_auc_score(y_true, proba[:, present], multi_class="ovr", average="macro", labels=classes[present])

def align_abs_coefs(clf, classes_all, n_features):
    abscoef = np.abs(clf.coef_)
    if abscoef.ndim == 1: abscoef = abscoef.reshape(1, -1)
    if abscoef.shape[0] == 1 and len(clf.classes_) == 2: abscoef = np.vstack([abscoef, abscoef])
    aligned = np.zeros((len(classes_all), n_features), dtype=float)
    for i, c in enumerate(clf.classes_):
        row_vec = abscoef[min(i, abscoef.shape[0]-1), :]
        aligned[list(classes_all).index(c), :] = row_vec
    return aligned

# ================= PLOTTING FUNCTIONS =================

def run_and_plot_variable_trajectory(X, y, feature_names, outdir, ts):
    print("[Plot] Generating Variable Trajectory Plot...")
    cfg = PLOT_CONFIG["trajectory"]
    cs = np.logspace(-3, 2, 20)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    coefs = []
    for c in cs:
        clf = LogisticRegression(C=c, penalty='l1', solver='liblinear', max_iter=2000, class_weight='balanced')
        clf.fit(X_scaled, y)
        coefs.append(clf.coef_.ravel() if clf.coef_.ndim == 1 else np.max(np.abs(clf.coef_), axis=0))
    coefs = np.array(coefs)
    plt.figure(figsize=cfg["figsize"])
    final_coefs = coefs[-1, :]
    top_indices = np.argsort(np.abs(final_coefs))[-10:]
    colors = plt.cm.jet(np.linspace(0, 1, len(feature_names)))
    for i in range(len(feature_names)):
        if i in top_indices:
            plt.plot(np.log10(cs), coefs[:, i], alpha=0.8, lw=2, color=colors[i], label=feature_names[i])
        else:
            plt.plot(np.log10(cs), coefs[:, i], alpha=0.3, lw=0.5, color='grey')
    plt.xlabel(cfg["xlabel"]); plt.ylabel(cfg["ylabel"]); plt.title(cfg["title"])
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Top 10")
    plt.grid(True, linestyle='--', alpha=0.5); plt.tight_layout()
    safe_savefig(with_ts(outdir / "Variable_Trajectory.png", ts)); plt.close()

def plot_cross_validation_curve(df_summary, best_C, outdir, ts):
    print("[Plot] Generating LASSO Cross-Validation Plot...")
    cfg = PLOT_CONFIG["cv"]
    df_plot = df_summary.copy()
    df_plot['LogLambda'] = np.log10(1 / df_plot['C'])
    df_plot['MisclassError'] = 1 - df_plot['accuracy_mean']
    df_plot = df_plot.sort_values('LogLambda')
    plt.figure(figsize=cfg["figsize"])
    plt.errorbar(df_plot['LogLambda'], df_plot['MisclassError'], yerr=df_plot['accuracy_std'], 
                 fmt='o-', color='red', ecolor='gray', capsize=3, label='Misclassification Error')
    plt.axvline(x=np.log10(1/best_C), color='black', linestyle=':', label=f'Selected C={best_C}')
    ax = plt.gca(); ylim = ax.get_ylim()
    for _, row in df_plot.iterrows():
        ax.text(row['LogLambda'], ylim[1], int(round(row['n_features_mean'])), ha='center', va='bottom', fontsize=9)
    plt.xlabel(cfg["xlabel"]); plt.ylabel(cfg["ylabel"]); plt.title(cfg["title"])
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    safe_savefig(with_ts(outdir / "LASSO_CV_Plot.png", ts)); plt.close()

def plot_probability_separation(y_true, y_prob, classes, outdir, ts):
    print("[Plot] Probability Separation...")
    cfg = PLOT_CONFIG["separation"]
    if len(classes) != 2: return
    pos = "KD" if "KD" in classes else classes[1]
    probs = y_prob[:, list(classes).index(pos)]
    df_plot = pd.DataFrame({'Diagnosis': y_true, 'Risk': probs})
    plt.figure(figsize=cfg["figsize"])
    sns.boxplot(x='Diagnosis', y='Risk', data=df_plot, palette="Set2", width=0.5, fliersize=0)
    sns.stripplot(x='Diagnosis', y='Risk', data=df_plot, color='black', alpha=0.1, jitter=True, size=2)
    plt.title(cfg["title"]); plt.ylabel(cfg["ylabel"]); plt.ylim(-0.05, 1.05)
    safe_savefig(with_ts(outdir / "Probability_Separation.png", ts)); plt.close()

def plot_calibration_curve_func(y_true, y_prob, classes, outdir, ts):
    print("[Plot] Calibration Curve...")
    cfg = PLOT_CONFIG["calibration"]
    if len(classes) != 2: return
    pos = "KD" if "KD" in classes else classes[1]
    probs = y_prob[:, list(classes).index(pos)]
    y_bin = (y_true == pos).astype(int)
    bs = brier_score_loss(y_bin, probs)
    prob_true, prob_pred = calibration_curve(y_bin, probs, n_bins=5, strategy='quantile')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=cfg["figsize"], gridspec_kw={'height_ratios': [3, 1]})
    ax1.plot(prob_pred, prob_true, marker='o', label=f'Model (Brier={bs:.3f})')
    ax1.plot([0, 1], [0, 1], '--', color='gray')
    ax1.set_ylabel(cfg["ylabel"]); ax1.legend(); ax1.set_title(cfg["title"])
    ax2.hist(probs, range=(0, 1), bins=20, histtype="stepfilled", alpha=0.3)
    ax2.set_xlabel(cfg["xlabel"]); ax2.set_ylabel("Count"); ax2.set_title(cfg.get("hist_title", "Distribution"))
    plt.tight_layout(); safe_savefig(with_ts(outdir / "Calibration_Plot.png", ts)); plt.close()

def plot_lasso_mean_roc(per_run_y, per_run_proba, classes_all, outdir, ts, acc_mean):
    print("[Plot] ROC Curve...")
    cfg = PLOT_CONFIG["roc"]
    classes_all = np.array(classes_all)
    base_fpr = np.linspace(0, 1, 200)
    tpr_mat, auc_list = [], []
    for y_true, proba in zip(per_run_y, per_run_proba):
        if len(classes_all) == 2:
            pos = "KD" if "KD" in classes_all else classes_all[1]
            y_bin = (y_true == pos).astype(int)
            scores = proba[:, list(classes_all).index(pos)]
            if np.unique(y_bin).size < 2: continue
            fpr, tpr, _ = roc_curve(y_bin, scores)
            auc_list.append(auc(fpr, tpr))
        else:
            try:
                fpr, tpr, _ = roc_curve(label_binarize(y_true, classes=classes_all).ravel(), proba.ravel())
                auc_list.append(auc(fpr, tpr))
            except: continue
        tpr_mat.append(np.interp(base_fpr, fpr, tpr))
    if not tpr_mat: return
    tpr_mat = np.vstack(tpr_mat); mean_tpr = tpr_mat.mean(axis=0); std_tpr = tpr_mat.std(axis=0)
    mean_tpr[0]=0; mean_tpr[-1]=1
    plt.figure(figsize=cfg["figsize"])
    plt.plot(base_fpr, mean_tpr, lw=2, label=f"Mean ROC (AUC={np.mean(auc_list):.3f})")
    plt.fill_between(base_fpr, np.maximum(mean_tpr-std_tpr,0), np.minimum(mean_tpr+std_tpr,1), alpha=0.2)
    plt.plot([0,1],[0,1],'--',lw=1)
    plt.title(f"{cfg.get('title_prefix', 'ROC')} (Mean AUC={np.mean(auc_list):.3f}) | Acc={acc_mean:.3f}")
    plt.xlabel(cfg["xlabel"]); plt.ylabel(cfg["ylabel"]); plt.legend(loc="lower right")
    safe_savefig(with_ts(outdir / "ROC_Curve.png", ts)); plt.close()

def plot_avg_confusion_matrix(cm_list, labels, outdir, ts):
    print("[Plot] Average Confusion Matrix...")
    cfg = PLOT_CONFIG["cm"]
    if not cm_list: return
    avg_cm = np.mean(np.array(cm_list), axis=0)
    plt.figure(figsize=cfg["figsize"])
    sns.heatmap(avg_cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"{cfg.get('title_prefix', 'Average Confusion Matrix')} ({len(cm_list)} runs)")
    plt.xlabel(cfg["xlabel"]); plt.ylabel(cfg["ylabel"])
    safe_savefig(with_ts(outdir / "Average_Confusion_Matrix.png", ts)); plt.close()

def plot_validation_frequency(feature_names, sel_counts, runs, outdir, ts, top_n=None, allowed_features=None):
    """Selection frequency per marker; restricted to allowed_features when given."""
    print(f"[Plot] Validation Selection Frequency...")
    cfg = PLOT_CONFIG["frequency"]
    freqs = sel_counts / runs
    df_freq = pd.DataFrame({"feature": feature_names, "frequency": freqs})
    
    if allowed_features is not None:
        # Filter: Keep ONLY markers that are in the allowed list (e.g. final model contributors)
        df_freq = df_freq[df_freq["feature"].isin(allowed_features)]
    else:
        # Default: Keep all > 0
        df_freq = df_freq[df_freq["frequency"] > 0]
    
    # Sort by frequency
    df_plot = df_freq.sort_values("frequency", ascending=False)
    
    # top_n applies only when no explicit allow list was given
    if top_n is not None and allowed_features is None:
        df_plot = df_plot.head(top_n)
        
    if df_plot.empty: return
    
    # Adjust figure size if many markers
    fig_h = max(cfg["figsize"][1], len(df_plot) * 0.25)
    plt.figure(figsize=(cfg["figsize"][0], fig_h))
    
    sns.barplot(x="frequency", y="feature", data=df_plot, color="#2a9d8f") 
    plt.title(cfg["title"]); plt.xlabel(cfg["xlabel"]); plt.xlim(0, 1.05)
    plt.grid(True, axis='x', linestyle='--', alpha=0.5); plt.tight_layout()
    safe_savefig(with_ts(outdir / "Validation_Frequency_Plot.png", ts)); plt.close()

def plot_final_model_coefficients(clf, feature_names, outdir, ts, top_n=None):
    """Coefficients of the final model; top_n=None shows every contributing marker."""
    print("[Plot] Final Model Coefficients (Non-Zero Only)...")
    cfg = PLOT_CONFIG["coef"]
    if clf.coef_.ndim == 1: coefs = clf.coef_
    else: coefs = clf.coef_[0] if clf.classes_.shape[0] == 2 else np.mean(np.abs(clf.coef_), axis=0)
    df_coef = pd.DataFrame({"feature": feature_names, "coefficient": coefs, "abs_coefficient": np.abs(coefs)})
    
    # Filter only non-zero
    df_coef = df_coef[df_coef["abs_coefficient"] > 0]
    df_coef = df_coef.sort_values("abs_coefficient", ascending=False)
    
    # Save full CSV always
    safe_to_csv(df_coef, with_ts(outdir / "Final_Model_NonZero_Coefficients.csv", ts))
    
    # Prepare plot data
    df_plot = df_coef.copy()
    if top_n is not None:
        df_plot = df_plot.head(top_n)
        
    if df_plot.empty: return df_coef 
    
    colors = ['#d62728' if x > 0 else '#1f77b4' for x in df_plot['coefficient']]
    
    # Adjust figure size if many markers
    fig_h = max(cfg["figsize"][1], len(df_plot) * 0.25)
    plt.figure(figsize=(cfg["figsize"][0], fig_h))
    
    sns.barplot(x="coefficient", y="feature", data=df_plot, palette=colors)
    plt.title(cfg["title"]); plt.xlabel(cfg["xlabel"])
    plt.grid(True, axis='x', linestyle='--', alpha=0.5); plt.tight_layout()
    safe_savefig(with_ts(outdir / "Final_Model_Coef_Plot.png", ts)); plt.close()
    return df_coef 

def get_pval_stars(p):
    if p < 0.0001: return "****"
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return "ns"

def plot_final_marker_intensity_grid(X_full, y, target_features, outdir, ts, n_cols=GRID_COLS, filename_suffix=""):
    """
    Saves to: Final_Model_BarChart_Grid_{suffix}.png
    """
    if not target_features: return
    print(f"[Plot] Advanced BarChart Grid for {len(target_features)} markers {filename_suffix}...")
    cfg = PLOT_CONFIG["grid"]
    subplot_w, subplot_h = cfg.get("subplot_size", (4, 4))
    plot_df = X_full[target_features].copy()
    plot_df["Group"] = y
    groups = sorted(plot_df["Group"].unique())
    colors = [GROUP_COLORS.get(g, "#888888") for g in groups]
    gmax = plot_df[target_features].max().max()
    p98 = np.percentile(plot_df[target_features].values.flatten(), 98)
    split = ENABLE_SPLIT_Y_AXIS and (gmax > p98 * 1.5)
    n_rows = math.ceil(len(target_features) / n_cols)
    fig = plt.figure(figsize=(n_cols * subplot_w, n_rows * subplot_h)) 
    outer = gridspec.GridSpec(n_rows, n_cols, figure=fig, wspace=0.3, hspace=0.4)
    for i, feat in enumerate(target_features):
        data = [plot_df[plot_df["Group"]==g][feat].dropna().values for g in groups]
        means = [np.mean(d) if len(d)>0 else 0 for d in data]
        stds = [np.std(d, ddof=1) if len(d)>1 else 0 for d in data]
        if len(data)==2: _, p = ttest_ind(data[0], data[1], equal_var=False)
        elif len(data)>2: _, p = f_oneway(*data)
        else: p = 1.0
        star = get_pval_stars(p)
        if split:
            inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i], height_ratios=[1,3], hspace=0.1)
            ax_top = fig.add_subplot(inner[0]); ax_btm = fig.add_subplot(inner[1])
            for ax in (ax_top, ax_btm):
                ax.bar(groups, means, yerr=stds, capsize=5, color=colors, alpha=0.9, edgecolor='k', width=BAR_WIDTH)
            ax_btm.set_ylim(0, p98*1.25); ax_top.set_ylim(max(gmax*0.8, p98*1.3), gmax*1.15)
            ax_top.spines['bottom'].set_visible(False); ax_btm.spines['top'].set_visible(False)
            ax_top.set_xticks([]); ax_top.set_title(f"{feat}\n{star}", fontweight='bold')
            ax_btm.tick_params(axis='x', rotation=45)
            if i % n_cols == 0: ax_btm.set_ylabel(cfg["ylabel"])
        else:
            ax = fig.add_subplot(outer[i])
            ax.bar(groups, means, yerr=stds, capsize=5, color=colors, alpha=0.9, edgecolor='k', width=BAR_WIDTH)
            ax.set_title(f"{feat}\n{star}", fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            if i % n_cols == 0: ax.set_ylabel(cfg["ylabel"])
    safe_savefig(with_ts(outdir / f"Final_Model_BarChart_Grid{filename_suffix}.png", ts)); plt.close()

def plot_marker_heatmap(X_full, y, target_features, outdir, ts, filename_suffix=""):
    """
    Generate a Clustermap for the selected markers.
    Saves to: Final_Model_Heatmap_{suffix}.png
    """
    if not target_features: return
    print(f"[Plot] Generating Heatmap for {len(target_features)} markers {filename_suffix}...")
    cfg = PLOT_CONFIG.get("heatmap", {"figsize": (12, 12)})
    
    # Prepare Data (Exactly the features passed in)
    df_plot = X_full[target_features].copy()
    
    # Map groups to colors for the row sidebar
    row_colors = pd.Series(y, index=df_plot.index).map(GROUP_COLORS)
    row_colors = row_colors.fillna("#cccccc") 
    
    try:
        # col_cluster=False ensures markers appear in the order of importance 
        g = sns.clustermap(df_plot, 
                           z_score=1, 
                           cmap="RdBu_r", 
                           center=0,
                           row_colors=row_colors,
                           col_cluster=False, 
                           figsize=cfg["figsize"],
                           dendrogram_ratio=(0.15, 0.15),
                           cbar_pos=(0.02, 0.8, 0.03, 0.15),
                           yticklabels=False)
        
        g.ax_heatmap.set_title(f"Selected Markers Heatmap (Top {len(target_features)})", pad=10)
        
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=GROUP_COLORS.get(g, "#ccc"), label=g) for g in np.unique(y)]
        plt.legend(handles=handles, title="Group", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        
        # Save with suffix
        safe_savefig(with_ts(outdir / f"Final_Model_Heatmap{filename_suffix}.png", ts))
        plt.close()
    except Exception as e:
        print(f" - [Error] Heatmap generation failed: {e}")

def run_lasso_once(X, y, seed, C_value):
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    tr, te = next(splitter.split(X, y))
    Xtr, Xte = X.iloc[tr], X.iloc[te]; ytr, yte = y[tr], y[te]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr); Xte = scaler.transform(Xte)
    clf = LogisticRegression(C=C_value, penalty="l1", solver="saga", multi_class="multinomial", class_weight="balanced", max_iter=5000)
    clf.fit(Xtr, ytr)
    ypred = clf.predict(Xte); proba = clf.predict_proba(Xte)
    classes = clf.classes_
    acc = accuracy_score(yte, ypred)
    f1 = f1_score(yte, ypred, average="macro")
    if len(classes) == 2:
        pos = "KD" if "KD" in classes else classes[1]
        auc_val = safe_auc_binary(yte, proba[:, list(classes).index(pos)], pos)
    else:
        auc_val = safe_auc_multiclass_ovr(yte, proba, classes)
    n_feat = np.sum(np.any(clf.coef_ != 0, axis=0)) if clf.coef_.ndim > 1 else np.sum(clf.coef_ != 0)
    cm = confusion_matrix(yte, ypred, labels=classes)
    coef_align = align_abs_coefs(clf, np.unique(y), X.shape[1])
    selected = (np.sum(np.abs(clf.coef_), axis=0) > 1e-5).astype(int)
    return {"acc": acc, "f1": f1, "auc": auc_val, "n_features": n_feat, "y_test": yte, "proba": proba, "classes": classes, "cm": cm, "coef_aligned": coef_align, "selected": selected}

def sweep_C_2025_logic(X, y, outdir, ts):
    print("Running C-Sweep (2025 Logic: Variable Seed)...")
    rows = []
    for C in C_SWEEP:
        metrics = []
        for t in range(C_SWEEP_TRIALS):
            s = SEED + 10000*t + int(C*1000) 
            metrics.append(run_lasso_once(X, y, s, C))
        df_m = pd.DataFrame(metrics)
        rows.append({"C": C, "accuracy_mean": df_m["acc"].mean(), "accuracy_std": df_m["acc"].std(), "f1_mean": df_m["f1"].mean(), "auc_mean": df_m["auc"].mean(), "n_features_mean": df_m["n_features"].mean()})
    df_sum = pd.DataFrame(rows)
    safe_to_csv(df_sum, with_ts(outdir / "c_sweep_summary.csv", ts))
    best = df_sum.sort_values(["f1_mean", "auc_mean", "accuracy_mean"], ascending=False).iloc[0]
    print(f"Best C: {best['C']} (F1={best['f1_mean']:.3f})")
    return float(best['C']), df_sum

def run_tsne_sweep_final(X_full, y, feature_df, outdir, ts):
    if feature_df.empty: return
    feats = feature_df["feature"].tolist()
    K = len(feats)
    print(f"\n[t-SNE] Starting t-SNE with All {K} Contributing Markers (P={SWEEP_PERPLEXITIES})...")
    cfg = PLOT_CONFIG["tsne"]
    classes = np.unique(y)
    
    if K < 2:
        print(" - Not enough markers for t-SNE.")
        return
        
    Xsel = RobustScaler().fit_transform(X_full[feats])
    logreg = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(sss.split(Xsel, y))
    logreg.fit(Xsel[tr], y[tr])
    lr_acc = accuracy_score(y[te], logreg.predict(Xsel[te]))
    for p in SWEEP_PERPLEXITIES:
        n_samples = Xsel.shape[0]; per_used = min(p, max(5.0, n_samples - 2))
        tsne_kwargs = dict(n_components=2, perplexity=per_used, learning_rate=TSNE_LEARNING_RATE, random_state=TSNE_RANDOM_STATE, init='pca')
        try: tsne = TSNE(n_iter=TSNE_NITER, **tsne_kwargs)
        except TypeError: tsne = TSNE(max_iter=TSNE_NITER, **tsne_kwargs)
        emb = tsne.fit_transform(Xsel)
        knn = KNeighborsClassifier(n_neighbors=1); knn.fit(emb, y)
        knn_acc = accuracy_score(y, knn.predict(emb)); sil = silhouette_score(emb, y)
        plt.figure(figsize=cfg["figsize"])
        for cls in classes:
            mask = y == cls
            plt.scatter(emb[mask, 0], emb[mask, 1], label=str(cls), s=25, alpha=0.8)
        template = cfg.get("title_template", "t-SNE All Contrib (K={K}), P={P}")
        title_text = template.replace("{K}", str(K)).replace("{P}", f"{per_used:.1f}")
        title_text += f"\n1NN={knn_acc:.3f}, Sil={sil:.3f}, LogRegTopK={lr_acc:.3f}"
        plt.title(title_text, pad=20, fontsize=11, fontweight='bold')
        plt.xlabel(cfg["xlabel"]); plt.ylabel(cfg["ylabel"]); plt.legend(loc='best'); plt.tight_layout()
        safe_savefig(with_ts(outdir / f"tSNE_AllContrib_K{K}_P{int(per_used)}.png", ts)); plt.close()
        print(f" - Generated: AllContrib_K={K}, P={per_used}")

def main():
    ts = now_ts()
    print(f"=== Pipeline Started @ {ts} ===")
    ensure_outdir(OUTDIR)
    if not IN_PATH.exists(): sys.exit("Input file missing")
    df = sanitize_df(load_table(IN_PATH))
    X, y, feat_names = split_xy(df, LABEL_COL)
    classes = np.unique(y)
    print(f"Loaded: N={len(X)}, Feat={X.shape[1]}, Classes={classes}")
    
    run_and_plot_variable_trajectory(X, y, feat_names, OUTDIR, ts)
    best_C, df_sweep = sweep_C_2025_logic(X, y, OUTDIR, ts)
    plot_cross_validation_curve(df_sweep, best_C, OUTDIR, ts)
    
    print(f"\n[Validation] Running {RUNS} iterations with C={best_C}...")
    pool_y, pool_prob, cm_list, acc_list, sel_counts = [], [], [], [], np.zeros(X.shape[1])
    for i in range(RUNS):
        res = run_lasso_once(X, y, SEED+i, best_C)
        prob_aligned = np.zeros((len(res["y_test"]), len(classes)))
        for j, c in enumerate(res["classes"]): prob_aligned[:, list(classes).index(c)] = res["proba"][:, j]
        pool_y.append(res["y_test"]); pool_prob.append(prob_aligned); cm_list.append(res["cm"]); acc_list.append(res["acc"]); sel_counts += res["selected"]
        if (i+1)%20==0: print(f" - Run {i+1} done.")
        
    plot_lasso_mean_roc(pool_y, pool_prob, classes, OUTDIR, ts, np.mean(acc_list))
    if pool_y:
        flat_y = np.concatenate(pool_y); flat_prob = np.concatenate(pool_prob)
        plot_probability_separation(flat_y, flat_prob, classes, OUTDIR, ts)
        plot_calibration_curve_func(flat_y, flat_prob, classes, OUTDIR, ts)
    plot_avg_confusion_matrix(cm_list, classes, OUTDIR, ts)
    
    print(f"\n[Final Model] Training on ALL {len(X)} samples...")
    scaler = StandardScaler(); X_s = scaler.fit_transform(X)
    clf_final = LogisticRegression(C=best_C, penalty="l1", solver="saga", multi_class="multinomial", class_weight="balanced", max_iter=5000, random_state=42)
    clf_final.fit(X_s, y)
    
    # Classification threshold: Youden's index, computed on the training samples
    print("\n[Auto-Cutoff] Calculating optimal risk threshold (Youden's Index)...")
    pos_label = "KD"
    if pos_label in clf_final.classes_:
        pos_idx = list(clf_final.classes_).index(pos_label)
        y_probs = clf_final.predict_proba(X_s)[:, pos_idx]
        y_true = (y == pos_label).astype(int)
        fpr, tpr, thresholds = roc_curve(y_true, y_probs)
        youden = tpr - fpr; best_idx = np.argmax(youden); optimal_cutoff = thresholds[best_idx]
        print(f" - Found Optimal Cutoff: {optimal_cutoff:.4f} (Sens: {tpr[best_idx]:.2f}, Spec: {1-fpr[best_idx]:.2f})")
        joblib.dump(optimal_cutoff, OUTDIR / "risk_threshold.joblib")
        print(f" - Saved: risk_threshold.joblib")
        
        # ROC over the full data set
        print(" - Generating Full Data ROC Curve...")
        full_auc = auc(fpr, tpr)
        plt.figure(figsize=PLOT_CONFIG["roc"]["figsize"])
        plt.plot(fpr, tpr, lw=2, label=f"Full Data ROC (AUC={full_auc:.3f})")
        plt.plot([0,1],[0,1],'--',lw=1, color='gray')
        plt.scatter(fpr[best_idx], tpr[best_idx], color='red', marker='*', s=150, zorder=5, label=f'Optimal Cutoff={optimal_cutoff:.2f}')
        plt.title(f"Full Data ROC Curve (AUC={full_auc:.3f})")
        plt.xlabel(PLOT_CONFIG["roc"]["xlabel"])
        plt.ylabel(PLOT_CONFIG["roc"]["ylabel"])
        plt.legend(loc="lower right")
        safe_savefig(with_ts(OUTDIR / "Full_Data_ROC_Curve.png", ts))
        plt.close()
    else:
        print(f" - [WARN] Class '{pos_label}' not found. Skipping cutoff calc and Full Data ROC.")
        
    # Coefficient plot: every contributing marker
    feat_df_sorted = plot_final_model_coefficients(clf_final, feat_names, OUTDIR, ts, top_n=None)

    # Selection-frequency plot: the 30 most frequently selected markers (Figure 2d).
    # Pass allowed_features=feat_df_sorted["feature"].tolist() instead to restrict
    # this plot to the final model's contributors.
    plot_validation_frequency(feat_names, sel_counts, RUNS, OUTDIR, ts, top_n=30)
    
    run_tsne_sweep_final(X, y, feat_df_sorted, OUTDIR, ts)
    
    # === PLOT SET 1: ALL CONTRIBUTING MARKERS ===
    print(f"\n[Plot Set 1] Generating Plots for ALL Contributing Markers...")
    all_feats = feat_df_sorted["feature"].tolist() # Already filtered for abs_coef > 0
    if all_feats:
        plot_final_marker_intensity_grid(X, y, all_feats, OUTDIR, ts, filename_suffix="_AllContributing")
        plot_marker_heatmap(X, y, all_feats, OUTDIR, ts, filename_suffix="_AllContributing")
    else:
        print(" - [Warn] No contributing markers found!")

    # === PLOT SET 2: CUSTOM TOP N MARKERS ===
    print(f"\n[Plot Set 2] Generating Plots for Top {TOPN} Markers...")
    top_feats = feat_df_sorted["feature"].head(TOPN).tolist()
    if top_feats:
        plot_final_marker_intensity_grid(X, y, top_feats, OUTDIR, ts, filename_suffix=f"_Top{TOPN}")
        plot_marker_heatmap(X, y, top_feats, OUTDIR, ts, filename_suffix=f"_Top{TOPN}")
    
    joblib.dump(clf_final, OUTDIR / "final_model.joblib")
    joblib.dump(scaler, OUTDIR / "final_scaler.joblib")
    joblib.dump(feat_names, OUTDIR / "feature_names.joblib")
    feat_df_sorted.head(TOPN).to_csv(with_ts(OUTDIR / "Final_Top_Markers_Ranked.csv", ts), index=False)
    
    print(f"\n=== Completed. Output: {OUTDIR} ===")

if __name__ == "__main__":
    main()