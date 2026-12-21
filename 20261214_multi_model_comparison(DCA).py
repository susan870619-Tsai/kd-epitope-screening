"""Benchmark of six classifiers on the KD vs control peptide-array data.

Produces Supplementary Figure 1: the six-classifier comparison and the
decision curve analysis. See README.md for the full script-to-figure map.

For each of N_REPEATS stratified 80/20 splits, six classifiers (Ridge, LASSO,
neural network, random forest, decision tree, linear SVM) are fitted and scored
on the held-out fifth. The script writes, per model, the distribution of
accuracy / AUC / sensitivity / specificity, an averaged ROC curve, an averaged
confusion matrix, and a decision curve; plus consensus feature-importance
tables and expression heatmaps across models.

Note: MLPClassifier does not accept class_weight, so the neural network is the
one model in the panel fitted without class balancing.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve, auc
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# Font settings for the figures
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

# Configuration
IN_PATH = Path(r"data/KD_all data.xlsx")        # input workbook
OUTDIR = Path(r"output/DCA_900DPI")             # output directory
LABEL_COL = "Group"                             # label column
TARGET_GROUPS = ["KD", "C"]                     # rows in any other group are skipped
SEED = 42                                       # base seed; run i uses SEED + i
N_REPEATS = 100                                 # train/test repeats

# Font sizes for the boxplots and the DCA figure
FONT_TITLE = 26
FONT_LABEL = 20
FONT_TICK = 24
FONT_LEGEND = 14

# Ensure output directory exists
OUTDIR.mkdir(parents=True, exist_ok=True)

# 1. Helper Functions
def load_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv": return pd.read_csv(path)
    elif ext in [".xlsx", ".xls"]: return pd.read_excel(path, engine="openpyxl")
    raise ValueError(f"Unknown file: {ext}")

def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:  # drop duplicate columns, strip header whitespace
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

def get_feature_importance(model, feature_names, model_name):
    """Extraction of feature importance or coefficients depending on model type"""
    importance = None
    
    if hasattr(model, "feature_importances_"):      # tree ensembles
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):                   # linear models
        if model.coef_.ndim > 1:
            importance = np.mean(np.abs(model.coef_), axis=0) 
        else:
            importance = np.abs(model.coef_) 
            
    if importance is not None:
        # Handle potential shape mismatch
        if len(importance) != len(feature_names):
             return None
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance,
            'Model': model_name
        })
    else:
        return None

def plot_average_confusion_matrix(cm_list, labels, title, filename):
    """Mean confusion matrix (counts) over the repeats."""
    if not cm_list: return
    avg_cm = np.mean(cm_list, axis=0)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(avg_cm, annot=True, fmt='.1f', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f"{title} (Avg of {len(cm_list)} Runs)")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename, dpi=900)
    plt.close()

def plot_mean_roc(tprs, aucs, accs, title, filename):
    """Mean ROC curve with +/- 1 SD shading."""
    mean_fpr = np.linspace(0, 1, 100)

    plt.figure(figsize=(6, 6))

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    # the legend reports the mean of the per-run AUCs, not the AUC of the mean curve
    mean_auc_legend = np.mean(aucs)
    std_auc = np.std(aucs)
    
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)
    
    plt.plot(mean_fpr, mean_tpr, color='b', label=rf'Mean ROC (AUC = {mean_auc_legend:.2f} $\pm$ {std_auc:.2f})' '\n' rf'(ACC = {mean_acc:.2f} $\pm$ {std_acc:.2f})', lw=2, alpha=0.8)   

    std_tpr = np.std(tprs, axis=0)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
    plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=0.2, label=r'$\pm$ 1 std. dev.')

    plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', alpha=0.8)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename, dpi=900)
    plt.close()

def plot_metric_distribution_boxplot(df_results, metric_name, filename):
    plt.figure(figsize=(10, 8))

    # group means, appended to the tick labels below in seaborn's own tick order
    means = df_results.groupby('Model')[metric_name].mean()

    ax = sns.boxplot(x='Model', y=metric_name, data=df_results, palette="Set2", showfliers=False, width=0.5)
    sns.stripplot(x='Model', y=metric_name, data=df_results, color='black', alpha=0.3, jitter=True, size=4)

    # Update x-labels
    current_labels = [label.get_text() for label in ax.get_xticklabels()]
    new_labels = [f"{label}\n({means[label]:.2f})" for label in current_labels]
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels(new_labels, fontsize=FONT_TICK)
    ax.tick_params(axis='y', labelsize=FONT_TICK)

    plt.title(f"Model Comparison - {metric_name} ({N_REPEATS} Runs)", fontsize=FONT_TITLE, fontweight='bold')
    plt.ylabel(metric_name, fontsize=FONT_LABEL)
    plt.xlabel("")
    plt.ylim(0, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=900)
    plt.close()

def plot_expression_heatmap(X_df, y, features, title, filename, labels_map):
    """Heatmap of the selected features over the full data set, samples sorted by group."""
    if not features: return
    
    heatmap_data = X_df[features].copy()
    heatmap_data['Group'] = y
    
    # Sort: C first, then KD (assuming C=0, KD=1)
    heatmap_data = heatmap_data.sort_values('Group')
    
    groups = heatmap_data['Group'].map(labels_map)
    data_matrix = heatmap_data.drop(columns=['Group']).T  # features x samples

    plt.figure(figsize=(12, len(features) * 0.4 + 2))

    # groups are separated by the sort above and named in the x-axis label
    sns.heatmap(data_matrix, cmap="viridis", xticklabels=False, yticklabels=True)
    plt.xlabel(f"Samples (Left: {labels_map[0]}, Right: {labels_map[1]})")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=900)
    plt.close()




def calculate_net_benefit(y_true, y_prob, thresholds):
    """
    Calculates Net Benefit for a range of thresholds.
    Net Benefit = (True Positives / N) - (False Positives / N) * (Threshold / (1 - Threshold))
    """
    net_benefits = []
    n = len(y_true)
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        
        if thresh == 1.0:
            nb = 0 # Avoid division by zero, though effectively treating none
        else:
            weight = thresh / (1 - thresh)
            nb = (tp / n) - (fp / n) * weight
            
        net_benefits.append(nb)
        
    return np.array(net_benefits)

def plot_average_dca(net_benefits_dic, thresholds, mean_y_test, title, filename):
    """
    Plots the Average DCA curve over multiple runs.
    Also plots 'Treat All' and 'Treat None' lines.
    net_benefits_dic: dict of model_name -> list of NB arrays (one per run)
    mean_y_test: average prevalence of positive class (approximate from all runs)
    """
    plt.figure(figsize=(10, 8))

    # 1. Treat None: NB = 0
    plt.plot(thresholds, np.zeros_like(thresholds), linestyle='--', color='black', label='Treat None', lw=2)
    
    # 2. Treat All: NB = p - (1-p)*thresh/(1-thresh)
    # prevalence is the mean over runs; the splits are stratified, so it varies little
    treat_all = []
    for t in thresholds:
        if t == 1.0:
            treat_all.append(-np.inf) # undefined
        else:
            treat_all.append(mean_y_test - (1 - mean_y_test) * t / (1 - t))
    
    plt.plot(thresholds, treat_all, linestyle=':', color='gray', label='Treat All', lw=2)

    # 3. Models
    colors = plt.cm.get_cmap('tab10', len(net_benefits_dic))
    
    for idx, (name, nb_list) in enumerate(net_benefits_dic.items()):
        mean_nb = np.mean(nb_list, axis=0)

        plt.plot(thresholds, mean_nb, label=name, lw=2.5, color=colors(idx))

    plt.ylim(bottom=-0.1, top=max(mean_y_test * 1.5, 0.5)) # Adjust y-limits reasonably
    plt.xlim(0, 1.0)
    plt.xlabel('Threshold Probability', fontsize=FONT_LABEL)
    plt.ylabel('Net Benefit', fontsize=FONT_LABEL)
    plt.title(title, fontsize=FONT_TITLE, fontweight='bold')
    plt.tick_params(axis='both', labelsize=FONT_TICK)
    plt.legend(loc="upper right", fontsize=FONT_LEGEND)
    plt.grid(linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=900)
    plt.close()


def main():
    print(f"=== Model Comparison (Repeated {N_REPEATS} Times) ===")
    
    # 1. Load Data
    if not IN_PATH.exists():
        print(f"Error: Input file not found at {IN_PATH}")
        return

    print(f"Loading data from {IN_PATH}...")
    df = sanitize_df(load_table(IN_PATH))
    df_filtered = df[df[LABEL_COL].isin(TARGET_GROUPS)].copy()
    X = df_filtered.drop(columns=[LABEL_COL]).select_dtypes(include=[np.number]).fillna(0.0)
    y = df_filtered[LABEL_COL]
    
    # LabelEncoder sorts the labels, so C = 0 and KD = 1; the positive class for
    # every ROC, DCA and sensitivity figure below is therefore KD.
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_
    label_map = {i: c for i, c in enumerate(classes)}
    print(f"Class Mapping: {label_map}")

    # Aggregators
    all_results = []
    
    # Dicts to store ROC/CM data per model
    # Key: Model Name
    models_tprs = {}
    models_aucs = {}
    models_accs = {}
    models_cms = {}
    
    # Accumulate importance
    all_importance_list = []

    mean_fpr = np.linspace(0, 1, 100) # Common base for interpolation
    dca_thresholds = np.linspace(0.01, 0.99, 99) # Thresholds for DCA (avoid 0 and 1 strictly if handled poorly)
    
    models_dca = {} # Store Net Benefits: {model: [array_run1, array_run2...]}
    prevalence_list = [] # Store prevalence of each run to average for Treat All line


    print(f"\nStarting {N_REPEATS} iterations...")
    
    for i in range(N_REPEATS):
        current_seed = SEED + i
        X_train, X_test, y_train, y_test_enc = train_test_split(
            X, y_enc, test_size=0.2, random_state=current_seed, stratify=y_enc
        )
        prevalence_list.append(np.mean(y_test_enc)) # Track prevalence
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        cv_folds = 5
        models = {
            "Ridge": LogisticRegressionCV(Cs=10, cv=cv_folds, penalty='l2', solver='lbfgs', max_iter=2000, class_weight='balanced', random_state=current_seed),
            "LASSO": LogisticRegressionCV(Cs=np.logspace(-2, 1, 10), cv=cv_folds, penalty='l1', solver='saga', max_iter=5000, class_weight='balanced', random_state=current_seed),
            "NNET": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=current_seed),
            "RF": RandomForestClassifier(n_estimators=100, random_state=current_seed, class_weight="balanced"),
            "DT": DecisionTreeClassifier(random_state=current_seed, class_weight="balanced"),
            "SVM": SVC(kernel='linear', probability=True, random_state=current_seed, class_weight="balanced"), 
        }
        


        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test_scaled)[:, 1]
            else:
                y_prob = model.decision_function(X_test_scaled) if hasattr(model, "decision_function") else y_pred
            
            # Record Metrics
            acc = accuracy_score(y_test_enc, y_pred)
            try: auc_val = roc_auc_score(y_test_enc, y_prob)
            except: auc_val = 0.5
            
            tn, fp, fn, tp = confusion_matrix(y_test_enc, y_pred).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            all_results.append({
                "Model": name, "Accuracy": acc, "AUC": auc_val, 
                "Sensitivity": sens, "Specificity": spec, "Iteration": i
            })
            
            # Record ROC data
            fpr, tpr, _ = roc_curve(y_test_enc, y_prob)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            
            if name not in models_tprs: models_tprs[name] = []
            models_tprs[name].append(interp_tpr)
            
            if name not in models_aucs: models_aucs[name] = []
            models_aucs[name].append(auc_val)

            if name not in models_accs: models_accs[name] = []
            models_accs[name].append(acc)

            # Record CM
            cm = confusion_matrix(y_test_enc, y_pred)
            if name not in models_cms: models_cms[name] = []
            models_cms[name].append(cm)
            
            # Record DCA Net Benefit
            net_benefit = calculate_net_benefit(y_test_enc, y_prob, dca_thresholds)
            if name not in models_dca: models_dca[name] = []
            models_dca[name].append(net_benefit)
            
            # Record Importance
            imp_df = get_feature_importance(model, X.columns, name)
            if imp_df is not None:
                all_importance_list.append(imp_df)
        
        if (i+1) % 5 == 0:
            print(f" Completed {i+1} / {N_REPEATS} runs...")

    # --- Generate Outputs ---
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUTDIR / "All_Runs_Metrics.csv", index=False)
    
    # 1. Boxplots (Metric Distributions)
    print("Generating Boxplots...")
    plot_metric_distribution_boxplot(results_df, "Accuracy", OUTDIR / "Comparison_Accuracy.png")
    plot_metric_distribution_boxplot(results_df, "AUC", OUTDIR / "Comparison_AUC.png")
    plot_metric_distribution_boxplot(results_df, "Sensitivity", OUTDIR / "Comparison_Sensitivity.png")
    plot_metric_distribution_boxplot(results_df, "Specificity", OUTDIR / "Comparison_Specificity.png")
    
    # 2. Average ROC & CM for each Model
    print("Generating Average ROC and Confusion Matrices...")
    plot_labels = [label_map[0], label_map[1]] # e.g. ["C", "KD"]
    
    for name in models_tprs.keys():
        # ROC
        plot_mean_roc(models_tprs[name], models_aucs[name], models_accs[name],
                      f"Average ROC - {name}", OUTDIR / f"{name}_Avg_ROC.png")
        # CM
        plot_average_confusion_matrix(models_cms[name], plot_labels, 
                                      f"Average Confusion Matrix - {name}", OUTDIR / f"{name}_Avg_ConfusionMatrix.png")

    # 2.5 Average DCA
    print("Generating Average DCA Plots...")
    mean_prevalence = np.mean(prevalence_list)
    # A. Combined DCA (All Models)
    plot_average_dca(models_dca, dca_thresholds, mean_prevalence, 
                     "Decision Curve Analysis (Average across runs)", OUTDIR / "Comparison_DCA.png")
    
    # B. One decision curve per model
    for name in models_dca.keys():
         plot_average_dca({name: models_dca[name]}, dca_thresholds, mean_prevalence,
                          f"Decision Curve Analysis - {name}", OUTDIR / f"{name}_Avg_DCA.png")


    # 3. Consensus feature selection and heatmaps
    print("Generating Consensus Marker Information...")
    if all_importance_list:
        all_imp = pd.concat(all_importance_list, ignore_index=True)
        # Avg importance across runs
        summary_imp = all_imp.groupby(['Model', 'Feature'])['Importance'].mean().reset_index()
        summary_imp.to_csv(OUTDIR / "Average_Feature_Importance.csv", index=False)
        
        # Global top markers: importances summed across models.
        global_imp_sum = summary_imp.groupby("Feature")["Importance"].sum().sort_values(ascending=False)
        top_30_global = global_imp_sum.head(30).index.tolist()
        
        # A. Heatmap of Importance (Model vs Feature)
        pivot_imp = summary_imp[summary_imp['Feature'].isin(top_30_global)].pivot(index='Feature', columns='Model', values='Importance')
        pivot_norm = (pivot_imp - pivot_imp.min()) / (pivot_imp.max() - pivot_imp.min()) # Normalize by col
        pivot_norm = pivot_norm.loc[top_30_global] 
        
        plt.figure(figsize=(8, 12))
        sns.heatmap(pivot_norm, cmap='viridis', annot=True, fmt=".2f")
        plt.title("Top 30 Consensus Markers (Avg Importance)")
        plt.tight_layout()
        plt.savefig(OUTDIR / "Top_Consensus_Importance_Heatmap.png", dpi=900)
        plt.close()
        
        # B. Expression heatmap of those top 30 features over the full data set,
        #    z-scored first
        scaler = StandardScaler()
        X_scaled_full = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        
        plot_expression_heatmap(X_scaled_full, y_enc, top_30_global, 
                                "Expression of Top 30 Consensus Markers (Full Dataset)", 
                                OUTDIR / "Top_Consensus_Expression_Heatmap.png",
                                label_map)

        # C. Per-model top 20 expression heatmap (full data set)
        for name in models_tprs.keys():
            # Get top 20 for this model
            model_imp = summary_imp[summary_imp['Model'] == name].sort_values('Importance', ascending=False)
            if not model_imp.empty:
                top_20 = model_imp.head(20)['Feature'].tolist()
                plot_expression_heatmap(X_scaled_full, y_enc, top_20,
                                        f"{name} Top 20 Markers Expression (Average Selection)",
                                        OUTDIR / f"{name}_Avg_Top20_Expression_Heatmap.png",
                                        label_map)

    print(f"\nAnalysis Completed. All outputs saved to: {OUTDIR}")

if __name__ == "__main__":
    main()
