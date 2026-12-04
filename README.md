# Müşteri Ayrılma Tahmini (Churn Prediction) — Ara Ödev

Bu repository, **Türkiye Yapay Zeka Akademisi** Makine Öğrenmesi eğitimi kapsamında hazırlanmış ara ödev çalışmasını içerir.

## Proje Amacı
Müşteri ayrılma (`churn`) problemi üzerinde uçtan uca temel bir makine öğrenmesi akışı kurmak:
- Veri inceleme ve eksik değer kontrolü
- Öznitelik mühendisliği (`abonelik_yili`, `destek_talebi_var_mi`, `gelir_grubu`)
- Ön işleme (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`)
- Stratified Train / Validation / Test bölme
- Model eğitimi ve karşılaştırması (`Logistic Regression`, `KNN`, `Decision Tree`)
- Test seti değerlendirmesi (`Confusion Matrix`, `Accuracy`, `Precision`, `Recall`, `F1-Score`)

## Nasıl Çalıştırılır?
```bash
pip install -r requirements.txt
python churn_pipeline.py
```

## Kısa Sonuç Yorumu
Validation setindeki F1-Score değerine göre en iyi model seçilerek test seti üzerinde değerlendirilmiştir. Müşteri kaybını erken yakalamak için `Recall` ve `F1-Score` metriklerinin `Accuracy` ile birlikte yorumlanması kritik bir adımdır.
