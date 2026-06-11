"""
preprocessing.py
================
Faz 3 EDA bulgularına dayalı veri hazırlama ve öznitelik mühendisliği modülü.

Kullanım:
    from src.preprocessing import load_and_prepare, split_data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare("data/raw/ai4i2020.csv")
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# ─── Sabitler ────────────────────────────────────────────────────────────────
HIGH_WEAR_THRESHOLD  = 200    # TWF arıza eşiği (dk)
LOW_SPEED_THRESHOLD  = 1380   # HDF/PWF arıza eşiği (rpm)
TARGET_COL           = "Machine failure"
DROP_COLS            = ["UDI", "Product ID"]


def load_data(filepath: str) -> pd.DataFrame:
    """Ham CSV verisini yükler ve temel bilgileri ekrana basar."""
    df = pd.read_csv(filepath)
    print(f"✅ Veri yüklendi: {df.shape[0]:,} satır × {df.shape[1]} sütun")
    print(f"   Arıza oranı: %{df[TARGET_COL].mean() * 100:.2f}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Faz 3 EDA bulgularına dayalı 6 türetilmiş öznitelik ekler.

    Eklenen öznitelikler:
        Power          : Torque × rpm           → PWF göstergesi
        Temp_Diff      : Process Temp − Air Temp → HDF göstergesi (eşik: 8.6 K)
        Wear_Torque    : Tool wear × Torque      → OSF bileşik göstergesi
        High_Wear_Flag : 1 if Tool wear ≥ 200   → TWF eşik bayrağı
        Low_Speed_Flag : 1 if rpm ≤ 1380        → HDF/PWF risk bayrağı
        Type_Encoded   : L=0, M=1, H=2          → Kategorik dönüşüm
    """
    df = df.copy()

    # 1. Güç — PWF arızasının fiziksel göstergesi
    df["Power"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]

    # 2. Sıcaklık Farkı — HDF eşiği bu fark üzerinden tanımlı
    df["Temp_Diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]

    # 3. Aşınma × Tork — OSF bileşik yük göstergesi
    df["Wear_Torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]

    # 4. İkili bayraklar
    df["High_Wear_Flag"] = (df["Tool wear [min]"] >= HIGH_WEAR_THRESHOLD).astype(int)
    df["Low_Speed_Flag"] = (df["Rotational speed [rpm]"] <= LOW_SPEED_THRESHOLD).astype(int)

    # 5. Type Label Encoding
    le = LabelEncoder()
    df["Type"] = le.fit_transform(df["Type"])

    print("✅ Öznitelik mühendisliği tamamlandı.")
    print(f"   Eklenen öznitelikler: Power, Temp_Diff, Wear_Torque, High_Wear_Flag, Low_Speed_Flag")
    return df


def split_data(df: pd.DataFrame, target: str = TARGET_COL,
               train_size: float = 0.70, val_size: float = 0.15,
               random_state: int = 42):
    """
    Veriyi %70 Train / %15 Validation / %15 Test olarak böler.
    Stratified sampling ile sınıf oranları korunur.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df.drop(columns=[target])
    y = df[target]

    # 1. Bölme: %70 train, %30 geçici
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(1 - train_size), random_state=random_state, stratify=y
    )

    # 2. Bölme: %15 val, %15 test (geçici %30 → 50/50)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    print(f"\n✅ Veri bölümleme tamamlandı (stratified):")
    print(f"   Train      : {X_train.shape[0]:,} satır  (%{len(X_train)/len(X)*100:.0f})"
          f"  | Arıza: %{y_train.mean()*100:.2f}")
    print(f"   Validation : {X_val.shape[0]:,} satır   (%{len(X_val)/len(X)*100:.0f})"
          f"  | Arıza: %{y_val.mean()*100:.2f}")
    print(f"   Test       : {X_test.shape[0]:,} satır   (%{len(X_test)/len(X)*100:.0f})"
          f"  | Arıza: %{y_test.mean()*100:.2f}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def load_and_prepare(filepath: str):
    """
    Tam pipeline: yükle → kimlik sütunlarını kaldır → öznitelik mühendisliği → böl.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    df = load_data(filepath)

    # Kimlik sütunlarını kaldır
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Öznitelik mühendisliği
    df = engineer_features(df)

    # Veri bölme
    return split_data(df)


if __name__ == "__main__":
    # Hızlı test
    splits = load_and_prepare("data/raw/ai4i2020.csv")
    print(f"\n   Özellik sayısı: {splits[0].shape[1]}")
    print(f"   Özellikler: {list(splits[0].columns)}")
