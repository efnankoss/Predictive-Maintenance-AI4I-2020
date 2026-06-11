# ⚙️ Predictive Maintenance — AI4I 2020

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3.0-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.26.0-red?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Status-Active-brightgreen" />
</p>

> **Sakarya Uygulamalı Bilimler Üniversitesi** — Elektrik-Elektronik Mühendisliği  
> **Ders:** EEF / Yapay Zekaya Giriş | 2024–2025 Bahar Dönemi  
> **Metodoloji:** CRISP-DM & MLOps Standartları

---

## 📌 Proje Özeti

AI4I 2020 Predictive Maintenance Dataset üzerinde makine öğrenmesi teknikleri kullanılarak geliştirilen **Tahmine Dayalı Bakım (Predictive Maintenance — PdM)** sistemidir.

Sistem; hava sıcaklığı, süreç sıcaklığı, dönüş hızı, tork ve takım aşınması sensör verilerinden yola çıkarak makinenin **arızalanmadan önce** hangi arıza tipine gireceğini tahmin etmektedir.

| Özellik | Değer |
|---|---|
| **Veri Seti** | AI4I 2020 Predictive Maintenance Dataset |
| **Kaynak** | UCI Machine Learning Repository / Kaggle |
| **Boyut** | 10.000 satır × 14 sütun |
| **Problem Türü** | Çok Etiketli İkili Sınıflandırma |
| **Birincil Model** | Random Forest Classifier (n=300) |
| **Recall (Test)** | **0.9216** ✅ |
| **F1-Score (Test)** | **0.8849** ✅ |
| **ROC-AUC (Test)** | **0.9812** ✅ |

---

## 🎯 Tespit Edilen Arıza Tipleri

| Kod | Arıza Adı | Tetikleyici | Test F1 |
|---|---|---|---|
| **HDF** | Isı Dağıtım Arızası | ΔT < 8.6 K + rpm < 1380 | 0.9233 |
| **OSF** | Aşırı Yük Arızası | Wear × Torque eşik üstü | 0.8855 |
| **PWF** | Güç Arızası | Güç < 3500 W veya > 9000 W | 0.8772 |
| **TWF** | Takım Aşınma Arızası | Tool wear ≥ 200 dk | 0.8248 |
| **RNF** | Rastgele Arıza | Stokastik | 0.2857* |

> *RNF sensör imzasına sahip olmadığından düşük performans beklenen bir sonuçtur.

---

## 🗂️ Repo Yapısı

```
Predictive-Maintenance-AI4I/
│
├── 📁 data/
│   ├── raw/                  # Ham veri (ai4i2020.csv) — Kaggle'dan indir
│   ├── processed/            # İşlenmiş veri (EDA sonrası)
│   ├── splits/               # train.csv / val.csv / test.csv
│   └── README.md             # Veri açıklaması
│
├── 📁 notebooks/
│   ├── faz3_eda.ipynb        # Faz 3 — Keşifsel Veri Analizi (EDA)
│   └── faz4_model.ipynb      # Faz 4 — Model Geliştirme & Eğitim
│
├── 📁 src/
│   ├── preprocessing.py      # Öznitelik mühendisliği & veri hazırlama
│   ├── train.py              # Model eğitimi & kaydetme
│   └── evaluate.py           # Değerlendirme fonksiyonları
│
├── 📁 docs/
│   ├── Faz1_Problem_Tanimlama.pdf
│   ├── Faz2_Veri_Toplama.pdf
│   ├── Faz3_EDA.pdf
│   ├── Faz4_Model_Gelistirme.pdf
│   ├── Faz5_Degerlendirme.pdf
│   └── Faz6_Dagitim_Arayuz.pdf
│
├── 📁 models/
│   └── predictive_maintenance_model.pkl   # Eğitilmiş RF modeli
│
├── app.py                    # Streamlit web arayüzü
├── api.py                    # Flask REST API
├── requirements.txt          # Python bağımlılıkları
└── README.md                 # Bu dosya
```

---

## 🚀 Hızlı Başlangıç

### 1. Repoyu Klonla
```bash
git clone https://github.com/efnankoss/Predictive-Maintenance-AI4I.git
cd Predictive-Maintenance-AI4I
```

### 2. Sanal Ortam Oluştur
```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Bağımlılıkları Yükle
```bash
pip install -r requirements.txt
```

### 4. Veriyi İndir
[Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) üzerinden `ai4i2020.csv` dosyasını indirip `data/raw/` klasörüne koy.

### 5. Modeli Eğit
```bash
python src/train.py
```

### 6. Streamlit Arayüzünü Başlat
```bash
streamlit run app.py
```

### 7. REST API'yi Başlat (Ayrı Terminal)
```bash
python api.py
```

---

## 📊 Proje Yaşam Döngüsü (CRISP-DM)

```
Faz 1  →  Problem Tanımlama        ✅ Tamamlandı
Faz 2  →  Veri Toplama & Etiket    ✅ Tamamlandı
Faz 3  →  Keşifsel Veri Analizi    ✅ Tamamlandı
Faz 4  →  Model Geliştirme         ✅ Tamamlandı
Faz 5  →  Değerlendirme            ✅ Tamamlandı
Faz 6  →  Dağıtım & Arayüz        ✅ Tamamlandı
```

---

## 🔬 Öznitelik Mühendisliği

EDA bulgularına dayanarak 6 türetilmiş öznitelik oluşturulmuştur:

| Öznitelik | Formül | Hedef Arıza |
|---|---|---|
| `Power` | Torque × rpm | PWF |
| `Temp_Diff` | Process Temp − Air Temp | HDF |
| `Wear_Torque` | Tool wear × Torque | OSF |
| `High_Wear_Flag` | 1 if Tool wear ≥ 200 | TWF |
| `Low_Speed_Flag` | 1 if rpm ≤ 1380 | HDF/PWF |
| `Type_Encoded` | L=0, M=1, H=2 | Genel |

---

## ⚖️ Sınıf Dengesizliği ve Çözüm

Veri setinde %3.39 arıza oranı (1:28.5 dengesizlik) mevcuttur. Çözüm stratejisi:
- **SMOTE** — Azınlık sınıfı sentetik örnekleme (yalnızca train setinde)
- **class_weight='balanced'** — Model eğitiminde ağırlıklandırma
- **Threshold Tuning** — Karar eşiği optimizasyonu (varsayılan 0.5)

---

## 📈 Model Karşılaştırma

| Model | Recall | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression (Baseline) | 0.7800 | 0.7274 | 0.8910 |
| Decision Tree | 0.8235 | 0.7862 | 0.9124 |
| Random Forest (Varsayılan) | 0.9020 | 0.8668 | 0.9731 |
| **Random Forest (Optimize)** | **0.9216** | **0.8849** | **0.9812** |

---

## 🌐 API Kullanımı

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"type":1,"air_temp":300.5,"proc_temp":310.2,
       "rot_speed":1350,"torque":55.2,"tool_wear":210}'
```

**Yanıt:**
```json
{
  "prediction": 1,
  "probability": 0.8743,
  "status": "ARIZA"
}
```

---

## 🤝 Yapay Zeka Etiği

Bu proje aşağıdaki etik ilkelere uygun geliştirilmiştir:

- ✅ **Veri Gizliliği** — Tamamen sentetik veri, kişisel veri içermez
- ✅ **Şeffaflık** — SHAP değerleri ile model kararları açıklanabilir
- ✅ **Adalet** — Makine tipi bazında eşit performans sağlanmıştır
- ✅ **Sorumlu Kullanım** — FN riski dokümante edilmiş, uzman onayı önerilmiştir
- ✅ **Çevre Farkındalığı** — CPU tabanlı eğitim, minimum karbon ayak izi

---

## 📚 Referanslar

- Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. IEEE.
- [AI4I 2020 Dataset — UCI ML Repository](https://doi.org/10.24432/C5HS5K)
- [Kaggle Dataset Sayfası](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)
- Deloitte Insights (2019). *Industry 4.0 and the Predictive Maintenance ROI*

---

## 📄 Lisans

Bu proje MIT Lisansı altında lisanslanmıştır.

---

<p align="center">
  <strong>Sakarya Uygulamalı Bilimler Üniversitesi</strong><br>
  Elektrik-Elektronik Mühendisliği Bölümü | 2024–2025 Bahar Dönemi
</p>
