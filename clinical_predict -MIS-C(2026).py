import pandas as pd
import joblib
import numpy as np
from pathlib import Path
import warnings
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, accuracy_score, 
    ConfusionMatrixDisplay, brier_score_loss
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")

# ================= configuration =================
# Set these paths for your own machine.
MODEL_DIR = Path("output") / "20260430"   # locked model written by the main model script (its OUTDIR)
INPUT_EXCEL = Path(r"data/MIS-C_test model.xlsx")   # independent MIS-C / COVID-19 cohort

# --- output directory ---
OUTPUT_DIR = Path(r"output/MIS-C")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_EXCEL = OUTPUT_DIR / "20260514.xlsx"
# Output image paths. See README.md for how these map to the paper's Figure 5.
OUTPUT_ROC_IMG = OUTPUT_DIR / "MISC_ROC.png"
OUTPUT_CM_IMG  = OUTPUT_DIR / "MISC_confusion_matrix.png"
OUTPUT_CAL_IMG = OUTPUT_DIR / "MISC_calibration.png"

# Ground-truth label
TRUE_LABEL_COL = "Group"   # column in the workbook holding the true group
# The model's classes are C and KD; for this cohort the risk score is the KD
# probability (column index 1).
TARGET_CLASS = "MIS-C"        # positive class
# ==========================================

def predict_clinical():
    print("=== 開始外部驗證 (External Validation) 程序 ===")
    
    # 1. Load the locked model, its scaler, its feature order and its threshold
    try:
        clf = joblib.load(MODEL_DIR / "final_model.joblib")
        scaler = joblib.load(MODEL_DIR / "final_scaler.joblib")
        train_feats = joblib.load(MODEL_DIR / "feature_names.joblib")
        
        try:
            risk_threshold = joblib.load(MODEL_DIR / "risk_threshold.joblib")
            print(f"成功載入最佳風險切點: {risk_threshold:.4f}")
        except FileNotFoundError:
            risk_threshold = 0.5
            print("警告：找不到切點檔案，使用預設值 0.5")
            
    except FileNotFoundError:
        print(f"錯誤：在 {MODEL_DIR} 找不到模型核心檔案。請確認路徑是否正確。")
        return

    # 2. Read the new data and align its columns to the training features
    if not INPUT_EXCEL.exists():
        print(f"錯誤：找不到輸入檔案 {INPUT_EXCEL}"); return
    
    df_new = pd.read_excel(INPUT_EXCEL, engine="openpyxl")
    df_new.columns = [str(c).strip() for c in df_new.columns]
    
    # Feature alignment. A feature absent from the new workbook is filled with 0.0,
    # which after scaler.transform() becomes a large negative z-score rather than a
    # neutral value.
    df_aligned = pd.DataFrame(columns=train_feats)
    for feat in train_feats:
        if feat in df_new.columns:
            df_aligned[feat] = df_new[feat]
        else:
            df_aligned[feat] = 0.0
    df_aligned = df_aligned.fillna(0.0).astype(float)

    # 3. Predict
    print(f"正在預測 {len(df_aligned)} 位獨立樣本...")
    X_new_scaled = scaler.transform(df_aligned)   # the scaler fitted on the discovery cohort
    probs = clf.predict_proba(X_new_scaled)
    
    # Index of the positive class in the model's own class order
    if TARGET_CLASS in clf.classes_:
        target_idx = list(clf.classes_).index(TARGET_CLASS)
    else:
        target_idx = 1
        print(f"注意：模型類別中未找到 '{TARGET_CLASS}'，預設使用索引 1。")
        
    risk_scores = probs[:, target_idx]

    # 4. Apply the locked threshold and write the per-subject report
    df_out = df_new.copy()
    df_out["Severe_Risk_Score"] = risk_scores
    y_pred_binary = (risk_scores >= risk_threshold).astype(int)
    
    df_out["Risk_Level"] = df_out["Severe_Risk_Score"].apply(
        lambda x: "High Risk" if x >= risk_threshold else "Low Risk"
    )
    df_out.to_excel(OUTPUT_EXCEL, index=False)
    print(f"預測報告已儲存至: {OUTPUT_EXCEL}")

    # ================= performance metrics and figures (paper Figure 5) =================
    if TRUE_LABEL_COL in df_new.columns:
        print("\n=== 計算外部驗證效能指標 ===")
        
        # Ground truth: target class = 1, everything else = 0
        y_true = df_new[TRUE_LABEL_COL].apply(lambda x: 1 if str(x).strip() == TARGET_CLASS else 0).values
        
        # --- A. Confusion matrix ---
        cm = confusion_matrix(y_true, y_pred_binary)
        
        plt.figure(figsize=(6, 5), dpi=300)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["COVID-19", "MIS-C"])
        disp.plot(cmap=plt.cm.Blues, values_format='d')
        plt.title(f"External Validation Confusion Matrix\n(N={len(y_true)}, Threshold={risk_threshold:.2f})")
        plt.savefig(OUTPUT_CM_IMG)
        plt.close()
        print(f"混淆矩陣圖已儲存: {OUTPUT_CM_IMG}")

        # Text metrics
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            acc = accuracy_score(y_true, y_pred_binary)
            print(f"Sensitivity: {sens:.2%}, Specificity: {spec:.2%}, Accuracy: {acc:.2%}")

        # --- B. ROC curve ---
        fpr, tpr, _ = roc_curve(y_true, risk_scores)
        roc_auc = auc(fpr, tpr)
        acc = accuracy_score(y_true, y_pred_binary)
        
        plt.figure(figsize=(6, 6), dpi=300)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}\nAccuracy = {acc:.2%}')
        plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'External Validation ROC (N={len(y_true)})')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(OUTPUT_ROC_IMG)
        plt.close()
        print(f"ROC 曲線圖已儲存: {OUTPUT_ROC_IMG}")

        # --- C. Calibration plot ---
        # the cohort is small, so 5 bins
        print("正在繪製校準曲線...")
        prob_true, prob_pred = calibration_curve(y_true, risk_scores, n_bins=5, strategy='uniform')
        bs = brier_score_loss(y_true, risk_scores)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 9), gridspec_kw={'height_ratios': [3, 1]}, dpi=300)
        
        # upper panel: calibration
        ax1.plot(prob_pred, prob_true, marker='o', linewidth=2, label=f'Model (Brier={bs:.3f})')
        ax1.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')
        ax1.set_ylabel('Fraction of Positives (Observed)')
        ax1.set_ylim([-0.05, 1.05]); ax1.set_xlim([-0.05, 1.05])
        ax1.legend(loc="upper left")
        ax1.set_title(f'External Validation Calibration (N={len(y_true)})\nBrier Score: {bs:.3f}')
        ax1.grid(True, linestyle='--', alpha=0.5)

        # lower panel: histogram of predicted probabilities
        ax2.hist(risk_scores, range=(0, 1), bins=5, histtype="stepfilled", color="tab:green", alpha=0.3, edgecolor="tab:green")
        ax2.set_xlabel('Predicted Probability')
        ax2.set_ylabel('Count')
        ax2.set_title('Probability Distribution (Independent Set)')
        ax2.grid(True, linestyle='--', alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUTPUT_CAL_IMG)
        plt.close()
        print(f"校準曲線圖已儲存: {OUTPUT_CAL_IMG}")
        
        # --- D. Per-marker bar chart and statistics ---
        # Welch t-test per marker, no correction for the number of markers tested.
        print("\n=== 計算 12 Markers 統計與繪製 Barchart ===")
        import scipy.stats as stats
        import seaborn as sns
        
        stat_results = []
        plot_data = []
        
        group1_mask = (y_true == 1)
        group0_mask = (y_true == 0)
        
        # markers the LASSO model gave a non-zero coefficient
        if hasattr(clf, 'coef_'):
            nonzero_idx = np.where(clf.coef_[0] != 0)[0]
            selected_feats = np.array(train_feats)[nonzero_idx]
        else:
            selected_feats = train_feats
        
        for feat in selected_feats:
            if feat in df_aligned.columns:
                g1_vals = df_aligned[feat].values[group1_mask]
                g0_vals = df_aligned[feat].values[group0_mask]
                
                # Welch's t-test
                if len(g1_vals) > 0 and len(g0_vals) > 0:
                    t_stat, p_val = stats.ttest_ind(g1_vals, g0_vals, equal_var=False)
                else:
                    t_stat, p_val = np.nan, np.nan
                
                mean_g1 = np.mean(g1_vals) if len(g1_vals) > 0 else np.nan
                sd_g1 = np.std(g1_vals, ddof=1) if len(g1_vals) > 1 else 0
                mean_g0 = np.mean(g0_vals) if len(g0_vals) > 0 else np.nan
                sd_g0 = np.std(g0_vals, ddof=1) if len(g0_vals) > 1 else 0
                
                if pd.notna(p_val):
                    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
                else:
                    sig = "N/A"
                    
                stat_results.append({
                    "Marker": feat,
                    f"Mean_{TARGET_CLASS}": mean_g1,
                    f"SD_{TARGET_CLASS}": sd_g1,
                    "Mean_Others": mean_g0,
                    "SD_Others": sd_g0,
                    "p_value": p_val,
                    "Significance": sig
                })
                
                for val in g1_vals:
                    plot_data.append({"Marker": feat, "Value": val, "Group": TARGET_CLASS})
                for val in g0_vals:
                    plot_data.append({"Marker": feat, "Value": val, "Group": "COVID-19"})
                    
        df_stats = pd.DataFrame(stat_results)
        stat_output_path = OUTPUT_DIR / "MISC_12_markers_statistics.xlsx"
        df_stats.to_excel(stat_output_path, index=False)
        print(f"統計結果已儲存至: {stat_output_path}")
        
        # --- export the per-marker values ---
        df_raw_export = df_aligned[list(selected_feats)].copy()
        df_raw_export.insert(0, "Group", df_new[TRUE_LABEL_COL].values)
        raw_output_path = OUTPUT_DIR / "MISC_12_markers_rawdata.xlsx"
        df_raw_export.to_excel(raw_output_path, index=False)
        print(f"12 Markers 原始數據已儲存至: {raw_output_path}")
        
        # bar chart
        if plot_data:
            df_plot = pd.DataFrame(plot_data)
            plt.figure(figsize=(14, 6), dpi=300)
            
            # error bars are the standard deviation
            try:
                ax = sns.barplot(data=df_plot, x="Marker", y="Value", hue="Group", errorbar='sd', capsize=0.1, palette="Set2")
            except Exception:
                # older seaborn
                ax = sns.barplot(data=df_plot, x="Marker", y="Value", hue="Group", ci='sd', capsize=0.1, palette="Set2")
            
            # significance markers
            y_min, y_max = ax.get_ylim()
            y_range = y_max - y_min
            for i, row in enumerate(stat_results):
                sig = row['Significance']
                if sig != "ns" and sig != "N/A":
                    max_h = max(row[f'Mean_{TARGET_CLASS}'] + row[f'SD_{TARGET_CLASS}'], 
                                row['Mean_Others'] + row['SD_Others'])
                    ax.text(i, max_h + y_range * 0.02, sig, ha='center', va='bottom', color='black', fontsize=12, fontweight='bold')
            ax.set_ylim(y_min, y_max + y_range * 0.1)
                
            plt.title(f"Markers Expression Level Comparison (N={len(y_true)})")
            plt.xticks(rotation=45, ha='right')
            plt.ylabel("Expression Value")
            plt.legend(title="Group", loc="upper right")
            plt.tight_layout()
            barchart_output_path = OUTPUT_DIR / "MISC_12_markers_barchart.png"
            plt.savefig(barchart_output_path)
            plt.close()
            print(f"Barchart 已儲存至: {barchart_output_path}")
        
    else:
        print(f"\n[提示] 找不到真實標籤欄位 '{TRUE_LABEL_COL}'，無法計算效能。")

    print("\n=== 外部驗證完成 ===")

if __name__ == "__main__":
    predict_clinical()