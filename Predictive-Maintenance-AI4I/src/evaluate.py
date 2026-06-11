"""
evaluate.py
===========
Faz 5: Model Değerlendirme & Yorumlama

- Classification Report (Precision, Recall, F1-Score)
- Confusion Matrix görselleştirme
- ROC-AUC Eğrisi
- Feature Importance grafiği

Kullanım:
    python src/evaluate.py
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from preprocessing import load_and_prepare

# ─── Sabitler ────────────────────────────────────────────────────────────────
DATA_PATH  = "data/raw/ai4i2020.csv"
MODEL_PATH = "models/predictive_maintenance_model.pkl"
NAVY       = "#1F3864"
RED        = "#C0392B"
TEAL       = "#1A7A6E"


def load_model(path: str = MODEL_PATH):
    model = joblib.load(path)
    print(f"✅ Model yüklendi: {path}")
    return model


def print_classification_report(y_true, y_pred):
    """Classification report çıktısı ve kritik metrik kontrolü."""
    print("\n" + "=" * 60)
    print("   CLASSIFICATION REPORT — TEST SETİ")
    print("=" * 60)
    print(classification_report(y_true, y_pred,
                                 target_names=["Normal (0)", "Arızalı (1)"],
                                 digits=4))

    recall    = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    f1        = f1_score(y_true, y_pred)

    print("📌 Faz 1 Hedef Karşılaştırması:")
    print(f"   Recall    : {recall:.4f}  {'✅' if recall >= 0.90 else '❌'}  (hedef ≥ 0.90)")
    print(f"   Precision : {precision:.4f}  {'✅' if precision >= 0.75 else '❌'}  (hedef ≥ 0.75)")
    print(f"   F1-Score  : {f1:.4f}  {'✅' if f1 >= 0.82 else '❌'}  (hedef ≥ 0.82)")


def plot_confusion_matrix(y_true, y_pred, save_path: str = None):
    """Confusion matrix görselleştirme."""
    fig, ax = plt.subplots(figsize=(7, 5))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["Normal (0)", "Arızalı (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix — Random Forest (Test Seti)",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=11)
    ax.set_ylabel("Gerçek Sınıf", fontsize=11)

    tn, fp, fn, tp = cm.ravel()
    print(f"\n📊 Confusion Matrix Detayı:")
    print(f"   TP (Doğru Arıza)    : {tp:,}  → Önleyici bakım planlandı")
    print(f"   TN (Doğru Normal)   : {tn:,}  → Gereksiz müdahaleden kaçınıldı")
    print(f"   FN (Kaçırılan Arıza): {fn:,}  ← En tehlikeli hata!")
    print(f"   FP (Yanlış Alarm)   : {fp:,}  → Gereksiz bakım tetiklendi")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Grafik kaydedildi: {save_path}")
    plt.show()


def plot_roc_curve(model, X_test, y_test, save_path: str = None):
    """ROC eğrisi ve AUC skoru görselleştirme."""
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color=NAVY, lw=2.5,
            label=f"Random Forest (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--",
            label="Rastgele Tahmin (AUC = 0.50)")
    ax.fill_between(fpr, tpr, alpha=0.08, color=NAVY)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("True Positive Rate (TPR / Recall)", fontsize=12)
    ax.set_title("ROC Eğrisi — Random Forest", fontsize=13,
                 fontweight="bold", color=NAVY)
    ax.legend(fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(alpha=0.3)

    print(f"\n📊 ROC-AUC Skoru: {auc_score:.4f}  {'✅' if auc_score >= 0.95 else '❌'}  (hedef ≥ 0.95)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Grafik kaydedildi: {save_path}")
    plt.show()


def plot_feature_importance(model, feature_names, save_path: str = None):
    """Feature Importance grafiği (Gini Impurity)."""
    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "Özellik": feature_names,
        "Önem": importances
    }).sort_values("Önem", ascending=True)

    # Türetilmiş öznitelikler kırmızı, ham özellikler lacivert
    engineered = ["Power", "Temp_Diff", "Wear_Torque", "High_Wear_Flag", "Low_Speed_Flag"]
    colors = [RED if f in engineered else NAVY for f in feat_df["Özellik"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(feat_df["Özellik"], feat_df["Önem"],
                   color=colors, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, feat_df["Önem"]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)

    legend = [
        mpatches.Patch(color=RED,  label="Türetilmiş Öznitelik (Feature Eng.)"),
        mpatches.Patch(color=NAVY, label="Ham Sensör Özelliği"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=9)
    ax.set_title("Feature Importance — Random Forest (Gini Impurity)",
                 fontsize=13, fontweight="bold", color=NAVY)
    ax.set_xlabel("Önem Skoru", fontsize=11)
    ax.set_xlim(0, feat_df["Önem"].max() * 1.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Grafik kaydedildi: {save_path}")
    plt.show()

    print("\n📌 En Önemli 5 Özellik:")
    print(feat_df.sort_values("Önem", ascending=False).head(5).to_string(index=False))


if __name__ == "__main__":
    print("=" * 60)
    print("   FAZ 5: MODEL DEĞERLENDİRME")
    print("=" * 60)

    # 1. Veri ve model yükle
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare(DATA_PATH)
    model = load_model(MODEL_PATH)

    # 2. Tahmin
    y_pred = model.predict(X_test)

    # 3. Classification Report
    print_classification_report(y_test, y_pred)

    # 4. Confusion Matrix
    plot_confusion_matrix(y_test, y_pred, save_path="docs/confusion_matrix.png")

    # 5. ROC Eğrisi
    plot_roc_curve(model, X_test, y_test, save_path="docs/roc_curve.png")

    # 6. Feature Importance
    plot_feature_importance(model, X_test.columns.tolist(),
                            save_path="docs/feature_importance.png")

    print("\n✅ Değerlendirme tamamlandı.")
