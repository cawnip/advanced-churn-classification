# Gelişmiş Churn Sınıflandırması — TensorFlow + Threshold Optimizasyonu

Kaggle veri seti üzerinde sınıf dengesizliği, dropout, erken durdurma ve iş odaklı karar eşiği optimizasyonunu bir arada kullanan gelişmiş sınıflandırma modeli.

## Proje Özeti

| | |
|---|---|
| **Problem tipi** | İkili sınıflandırma (Churn / Churn değil) |
| **Model** | TensorFlow / Keras sinir ağı |
| **Veri** | Kaggle gerçek churn veri seti |
| **Öne çıkan teknik** | Maliyet bazlı threshold optimizasyonu |

## Özellikler

- `class_weight` ile sınıf dengesizliği yönetimi
- `Dropout` ve `BatchNormalization` ile overfitting kontrolü
- `EarlyStopping` ve `ReduceLROnPlateau` callback'leri
- Üç farklı karar eşiği karşılaştırması:
  - Varsayılan (0.50)
  - F2-score ile optimize (recall öncelikli)
  - Maliyet bazlı (FP/FN maliyetine göre)
- Confusion matrix, classification report, ROC eğrisi

## Neden Threshold Optimizasyonu?

Churn tespitinde bir müşteriyi kaçırmak (FN), yanlış alarm vermekten (FP) çok daha maliyetlidir. Sabit 0.5 eşiği yerine validation verisi üzerinde iş hedefine göre optimize edilmiş eşik kullanılır.

## Proje Yapısı

```
day23/
├── tensorflow_churn_classification_advanced.ipynb   # Model ve threshold analizi
├── kaggle_veri.csv                                  # Churn veri seti
├── requirements.txt
└── .gitignore
```

## Kurulum

```bash
pip install -r requirements.txt
jupyter notebook tensorflow_churn_classification_advanced.ipynb
```

## Kullanılan Kütüphaneler

- TensorFlow / Keras
- NumPy, Pandas
- scikit-learn
