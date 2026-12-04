"""
Makine Öğrenmesi Ara Ödevi: Müşteri Ayrılma Tahmini (Churn Prediction)
Türkiye Yapay Zeka Akademisi

Amaç:
    Küçük ve anlaşılır bir müşteri ayrılma veri seti üzerinden veri inceleme,
    eksik veri yönetimi, öznitelik üretme, kategorik kodlama, ölçekleme,
    train-validation-test bölme, model eğitimi (Logistic Regression, KNN ve
    Decision Tree) ve sınıflandırma metrikleriyle değerlendirme adımlarını
    tek bir Python dosyasında uygulamak.

Kullanılan Kütüphaneler:
    - numpy
    - pandas
    - scikit-learn

Çalıştırma Adımları:
    1. Gerekli kütüphaneleri kurun:
       pip install -r requirements.txt
    2. Betiği çalıştırın:
       python churn_pipeline.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def create_synthetic_churn_data(n_samples: int = 240, random_state: int = 42) -> pd.DataFrame:
    """En az 100 satırlık sentetik müşteri ayrılma (churn) veri seti üretir."""
    rng = np.random.default_rng(random_state)

    yas = rng.integers(19, 68, size=n_samples).astype(float)
    gelir = np.round(rng.normal(loc=42000, scale=14000, size=n_samples).clip(15000, 95000), 2)
    abonelik_suresi = rng.integers(1, 61, size=n_samples).astype(float)  # ay cinsinden
    destek_talebi_sayisi = rng.poisson(lam=1.6, size=n_samples).astype(float)
    sehir = rng.choice(["Istanbul", "Ankara", "Izmir", "Konya", "Bursa"], size=n_samples)
    uyelik_tipi = rng.choice(["Standart", "Pro", "Kurumsal"], size=n_samples, p=[0.5, 0.35, 0.15])

    # Mantıklı bir churn olasılığı kurgula (kısa abonelik + yüksek destek talebi -> daha yüksek churn)
    logit = (
        -1.1
        - 0.045 * abonelik_suresi
        + 0.42 * destek_talebi_sayisi
        - 0.000015 * gelir
        + np.where(uyelik_tipi == "Standart", 0.45, np.where(uyelik_tipi == "Pro", 0.0, -0.5))
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(n=1, p=prob_churn, size=n_samples)

    df = pd.DataFrame(
        {
            "yas": yas,
            "gelir": gelir,
            "abonelik_suresi": abonelik_suresi,
            "destek_talebi_sayisi": destek_talebi_sayisi,
            "sehir": sehir,
            "uyelik_tipi": uyelik_tipi,
            "churn": churn,
        }
    )

    # Gerçekçilik için bazı sütunlara kontrollü eksik değer (NaN) ekle
    missing_gelir_idx = rng.choice(n_samples, size=10, replace=False)
    missing_yas_idx = rng.choice(n_samples, size=8, replace=False)
    df.loc[missing_gelir_idx, "gelir"] = np.nan
    df.loc[missing_yas_idx, "yas"] = np.nan

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Yeni öznitelikler üretir."""
    engineered = df.copy()
    engineered["abonelik_yili"] = np.round(engineered["abonelik_suresi"] / 12.0, 2)
    engineered["destek_talebi_var_mi"] = (engineered["destek_talebi_sayisi"] > 0).astype(int)
    engineered["gelir_grubu"] = pd.cut(
        engineered["gelir"],
        bins=[0, 35000, 55000, float("inf")],
        labels=["Dusuk", "Orta", "Yuksek"],
    ).astype(str)
    # Gelir eksikse grubu da eksik işaretle
    engineered.loc[engineered["gelir"].isna(), "gelir_grubu"] = np.nan
    return engineered


def main() -> None:
    # 1. Veri setini oluştur (veya CSV varsa pd.read_csv("musteri_churn.csv") ile oku)
    df = create_synthetic_churn_data(n_samples=240, random_state=42)

    print("=" * 60)
    print("1. İLK 5 SATIR")
    print("=" * 60)
    print(df.head())

    print("\n" + "=" * 60)
    print("2. SATIR-SÜTUN SAYISI VE HEDEF DEĞİŞKEN (CHURN) DAĞILIMI")
    print("=" * 60)
    print(f"Satır sayısı: {df.shape[0]}, Sütun sayısı: {df.shape[1]}")
    print("\nChurn sınıf sayıları:")
    print(df["churn"].value_counts())
    print("\nChurn sınıf oranları:")
    print(df["churn"].value_counts(normalize=True).round(3))

    print("\n" + "=" * 60)
    print("3. EKSİK DEĞER KONTROLÜ (ÖN İŞLEME ÖNCESİ)")
    print("=" * 60)
    print(df.isna().sum())

    # 2. Öznitelik üretme
    df_feat = add_features(df)

    target_col = "churn"
    X = df_feat.drop(columns=[target_col])
    y = df_feat[target_col]

    # 3. Train / Validation / Test bölme (%60 Train, %20 Validation, %20 Test - stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=42,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42,
    )

    print("\n" + "=" * 60)
    print("4. VERİ BÖLME BOYUTLARI (TRAIN / VALIDATION / TEST)")
    print("=" * 60)
    print(f"Train      : {X_train.shape[0]} satır | churn ortalaması: {y_train.mean():.3f}")
    print(f"Validation : {X_val.shape[0]} satır | churn ortalaması: {y_val.mean():.3f}")
    print(f"Test       : {X_test.shape[0]} satır | churn ortalaması: {y_test.mean():.3f}")

    # 4. Ön işleme pipeline'ı (Eksik değer doldurma + Ölçekleme + One-Hot Encoding)
    numeric_features = [
        "yas",
        "gelir",
        "abonelik_suresi",
        "destek_talebi_sayisi",
        "abonelik_yili",
        "destek_talebi_var_mi",
    ]
    categorical_features = ["sehir", "uyelik_tipi", "gelir_grubu"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # 5. Modelleri tanımla ve eğit
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree (max_depth=4)": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    trained_pipelines = {}
    val_results = []

    print("\n" + "=" * 60)
    print("5. VALIDATION SETİ MODEL KARŞILAŞTIRMASI")
    print("=" * 60)

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe

        y_val_pred = pipe.predict(X_val)
        acc = accuracy_score(y_val, y_val_pred)
        prec = precision_score(y_val, y_val_pred, zero_division=0)
        rec = recall_score(y_val, y_val_pred, zero_division=0)
        f1 = f1_score(y_val, y_val_pred, zero_division=0)

        val_results.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
            }
        )

    val_df = pd.DataFrame(val_results).sort_values(by="F1-Score", ascending=False)
    print(val_df.to_string(index=False))

    # Validation F1-Score'una göre en iyi modeli seç
    best_model_name = val_df.iloc[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]

    print("\n" + "=" * 60)
    print(f"6. SEÇİLEN MODELİN TEST SETİ DEĞERLENDİRMESİ: {best_model_name}")
    print("=" * 60)

    y_test_pred = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred, zero_division=0)
    test_rec = recall_score(y_test, y_test_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

    print("Confusion Matrix [satır: gerçek (0, 1), sütun: tahmin (0, 1)]:")
    print(cm)
    print(f"\nAccuracy  : {test_acc:.4f}")
    print(f"Precision : {test_prec:.4f}")
    print(f"Recall    : {test_rec:.4f}")
    print(f"F1-Score  : {test_f1:.4f}")

    print("\nDetaylı Sınıflandırma Raporu:")
    print(classification_report(y_test, y_test_pred, target_names=["Kalır (0)", "Ayrılır (1)"], zero_division=0))

    print("=" * 60)
    print("7. KISA YORUM")
    print("=" * 60)
    print(
        f"Validation F1-Score metriğine göre en başarılı model '{best_model_name}' oldu. "
        "Müşteri ayrılma (churn) gibi iş problemlerinde yalnızca accuracy yerine F1 ve recall değerlerine "
        "bakmak önemlidir; çünkü ayrılacak müşteriyi gözden kaçırmak (false negative) doğrudan müşteri kaybı "
        "anlamına gelir. Sentetik veri setinde ayrılma olasılığı abonelik süresi ve destek talebi gibi "
        "değişkenlerle düzgün bir sınır oluşturduğu için doğrusal veya mesafe/ağaç tabanlı karar sınırları "
        "bu boyutta tutarlı sonuç verir. Gerçek veride sınıf dengesizliği, gürültü ve doğrusal olmayan "
        "ilişkiler arttıkça farklı modeller öne çıkabilir; bu nedenle hiperparametre optimizasyonu ve "
        "çapraz doğrulama ile test edilmesi gerekir."
    )


if __name__ == "__main__":
    main()
