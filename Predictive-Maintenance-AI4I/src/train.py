"""
train.py
========
Faz 4: Model Geliştirme & Eğitim

SMOTE ile sınıf dengesizliği giderme ve
Random Forest Classifier eğitimi + kaydetme.

Kullanım:
    python src/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from imblearn.over_sampling import SMOTE

from preprocessing import load_and_prepare

# ─── Sabitler ────────────────────────────────────────────────────────────────
DATA_PATH   = "data/raw/ai4i2020.csv"
MODEL_PATH  = "models/predictive_maintenance_model.pkl"
RANDOM_STATE = 42


def apply_smote(X_train, y_train):
    """SMOTE ile azınlık sınıfı örneklerini dengeler (yalnızca train setinde)."""
    print("\n⚙️  SMOTE uygulanıyor...")
    print(f"   Önce  → 0: {(y_train==0).sum():,}  |  1: {(y_train==1).sum():,}")

    smote = SMOTE(random_state=RANDOM_STATE)
    X_sm, y_sm = smote.fit_resample(X_train, y_train)

    print(f"   Sonra → 0: {(y_sm==0).sum():,}  |  1: {(y_sm==1).sum():,}")
    print("✅ SMOTE tamamlandı.")
    return X_sm, y_sm


def train_baseline(X_train_sm, y_train_sm):
    """Baseline model: Logistic Regression."""
    print("\n📌 Baseline model eğitiliyor (Logistic Regression)...")
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_sm, y_train_sm)
    print("✅ Baseline model hazır.")
    return lr


def train_random_forest(X_train_sm, y_train_sm, optimize: bool = True):
    """
    Random Forest Classifier eğitir.

    optimize=True ise RandomizedSearchCV ile hiperparametre araması yapar.
    optimize=False ise varsayılan parametrelerle hızlı eğitim yapar.
    """
    if optimize:
        print("\n🔍 Hiperparametre optimizasyonu başlatılıyor (RandomizedSearchCV)...")
        param_grid = {
            "n_estimators":      [100, 200, 300, 500],
            "max_depth":         [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf":  [1, 2, 4],
            "max_features":      ["sqrt", "log2"],
        }
        rf = RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
        search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=param_grid,
            n_iter=30,
            scoring="f1",
            cv=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
        )
        search.fit(X_train_sm, y_train_sm)
        best_model = search.best_estimator_
        print(f"\n✅ En iyi parametreler: {search.best_params_}")
        print(f"   CV F1-Score: {search.best_score_:.4f}")
    else:
        print("\n⏳ Random Forest eğitiliyor (varsayılan parametreler)...")
        best_model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        best_model.fit(X_train_sm, y_train_sm)
        print("✅ Model eğitimi tamamlandı.")

    return best_model


def save_model(model, path: str = MODEL_PATH):
    """Modeli .pkl formatında kaydeder."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"\n💾 Model kaydedildi: {path}")


if __name__ == "__main__":
    print("=" * 60)
    print("   FAZ 4: MODEL EĞİTİMİ")
    print("=" * 60)

    # 1. Veri hazırlama
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare(DATA_PATH)

    # 2. SMOTE
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    # 3. Baseline
    baseline = train_baseline(X_train_sm, y_train_sm)

    # 4. Random Forest (optimize=True → GridSearch, optimize=False → hızlı eğitim)
    rf_model = train_random_forest(X_train_sm, y_train_sm, optimize=True)

    # 5. Kaydet
    save_model(rf_model)

    # 6. Hızlı validation skoru
    from sklearn.metrics import f1_score, recall_score
    y_val_pred = rf_model.predict(X_val)
    print(f"\n📊 Validation Sonuçları:")
    print(f"   Recall    : {recall_score(y_val, y_val_pred):.4f}")
    print(f"   F1-Score  : {f1_score(y_val, y_val_pred):.4f}")
    print("\n✅ Eğitim tamamlandı. Test değerlendirmesi için: python src/evaluate.py")
