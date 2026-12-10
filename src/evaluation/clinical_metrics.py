import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    auc,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error
)
from scipy import stats

class ClinicalEvaluator:
    """
    Modul Evaluasi Klinis untuk Validasi Alat Skrining Hemoglobin Non-Invasif
    sesuai standar evaluasi instrumen diagnostik medis (Bland-Altman & ROC Analysis).
    """
    def __init__(self, output_dir: Path | str = "reports/clinical_evaluation"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Konfigurasi visualisasi
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    def bland_altman_analysis(
        self,
        y_true_hb: np.ndarray,
        y_pred_hb: np.ndarray,
        save_filename: str = "bland_altman_plot.png"
    ) -> dict:
        """
        Analisis Bland-Altman: Gold standard dalam studi klinis untuk mengukur
        kesepakatan (Agreement) antara metode baru (AI Optik) vs metode acuan (Lab CBC Darah Vena).
        """
        y_true = np.array(y_true_hb, dtype=np.float64)
        y_pred = np.array(y_pred_hb, dtype=np.float64)

        mean_vals = (y_true + y_pred) / 2.0
        diffs = y_pred - y_true  # AI - Lab (Selisih bias)

        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs, ddof=1)

        # Limits of Agreement (LoA) 95% = mean ± 1.96 * SD
        loa_upper = mean_diff + 1.96 * std_diff
        loa_lower = mean_diff - 1.96 * std_diff

        # Visualisasi Bland-Altman Plot
        plt.figure(figsize=(8, 6), dpi=300)
        plt.scatter(mean_vals, diffs, alpha=0.65, color="#1e40af", edgecolors="none", s=50, label="Data Pasien")
        plt.axhline(mean_diff, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Mean Bias ({mean_diff:+.2f} g/dL)")
        plt.axhline(loa_upper, color="#059669", linestyle=":", linewidth=1.5, label=f"+1.96 SD ({loa_upper:+.2f} g/dL)")
        plt.axhline(loa_lower, color="#059669", linestyle=":", linewidth=1.5, label=f"-1.96 SD ({loa_lower:+.2f} g/dL)")

        plt.title("Bland-Altman Agreement Plot: AI Konjungtiva vs Lab CBC", fontsize=12, fontweight="bold")
        plt.xlabel("Rata-rata Hemoglobin: (AI + Lab) / 2 (g/dL)", fontsize=10)
        plt.ylabel("Selisih Pengukuran: (AI - Lab) (g/dL)", fontsize=10)
        plt.legend(loc="upper right", frameon=True)
        plt.tight_layout()

        plot_path = self.output_dir / save_filename
        plt.savefig(plot_path)
        plt.close()

        # Korelasi Pearson (r)
        r_val, p_val = stats.pearsonr(y_true, y_pred)

        return {
            "mean_bias_g_dl": round(float(mean_diff), 3),
            "std_difference": round(float(std_diff), 3),
            "loa_upper_95": round(float(loa_upper), 3),
            "loa_lower_95": round(float(loa_lower), 3),
            "pearson_r": round(float(r_val), 3),
            "p_value": float(p_val),
            "plot_saved_to": str(plot_path)
        }

    def diagnostic_accuracy_metrics(
        self,
        y_true_binary: np.ndarray,
        y_pred_prob: np.ndarray,
        threshold: float = 0.5,
        save_roc_filename: str = "roc_curve.png",
        save_cm_filename: str = "confusion_matrix.png"
    ) -> dict:
        """
        Menghitung Sensitivitas, Spesifisitas, PPV, NPV, dan kurva ROC-AUC.
        Sensitivitas tinggi (>90%) adalah syarat wajib alat skrining medis anemia.
        """
        y_true = np.array(y_true_binary, dtype=int)
        y_prob = np.array(y_pred_prob, dtype=np.float64)
        y_pred = (y_prob >= threshold).astype(int)

        # Confusion Matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall (Kemampuan mendeteksi orang sakit)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Kemampuan mendeteksi orang sehat
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0          # Positive Predictive Value
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0          # Negative Predictive Value
        accuracy = (tp + tn) / (tp + tn + fp + fn)

        # ROC Curve & AUC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)

        # Plot ROC Curve
        plt.figure(figsize=(7, 6), dpi=300)
        plt.plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate (1 - Spesifisitas)", fontsize=10)
        plt.ylabel("True Positive Rate (Sensitivitas)", fontsize=10)
        plt.title("Receiver Operating Characteristic (ROC) - Deteksi Anemia", fontsize=12, fontweight="bold")
        plt.legend(loc="lower right")
        plt.tight_layout()
        roc_path = self.output_dir / save_roc_filename
        plt.savefig(roc_path)
        plt.close()

        # Plot Confusion Matrix
        plt.figure(figsize=(5, 4.5), dpi=300)
        cm_data = np.array([[tn, fp], [fn, tp]])
        sns.heatmap(
            cm_data,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Anemic"],
            yticklabels=["Normal", "Anemic"]
        )
        plt.xlabel("Prediksi AI", fontsize=10)
        plt.ylabel("Ground Truth (Lab CBC)", fontsize=10)
        plt.title("Confusion Matrix", fontsize=11, fontweight="bold")
        plt.tight_layout()
        cm_path = self.output_dir / save_cm_filename
        plt.savefig(cm_path)
        plt.close()

        return {
            "sensitivity": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
            "ppv_precision": round(float(ppv), 4),
            "npv": round(float(npv), 4),
            "accuracy": round(float(accuracy), 4),
            "auc_roc": round(float(roc_auc), 4),
            "true_positive": int(tp),
            "false_negative": int(fn),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "roc_plot_path": str(roc_path),
            "cm_plot_path": str(cm_path)
        }

