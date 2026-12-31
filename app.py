
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# =====================================
# 1. KONFIGURASI PATH
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "E Commerce Dataset.xlsx"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "random_forest_churn_ros.pkl"
)

# =====================================
# 2. LOAD DATASET DAN MODEL
# =====================================

df = pd.read_excel(DATA_PATH, sheet_name="E Comm")
model = joblib.load(MODEL_PATH)

# =====================================
# 3. DAFTAR FITUR MODEL
# =====================================

FEATURES = [
    "Tenure",
    "PreferredLoginDevice",
    "CityTier",
    "WarehouseToHome",
    "PreferredPaymentMode",
    "Gender",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "PreferedOrderCat",
    "SatisfactionScore",
    "MaritalStatus",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount"
]

# =====================================
# 4. NILAI DEFAULT INPUT PREDIKSI
# =====================================

DEFAULT_VALUES = {
    "Tenure": 9.0,
    "PreferredLoginDevice": "Mobile Phone",
    "CityTier": 1.0,
    "WarehouseToHome": 14.0,
    "PreferredPaymentMode": "Debit Card",
    "Gender": "Male",
    "HourSpendOnApp": 3.0,
    "NumberOfDeviceRegistered": 4.0,
    "PreferedOrderCat": "Mobile Phone",
    "SatisfactionScore": 3.0,
    "MaritalStatus": "Married",
    "NumberOfAddress": 3.0,
    "Complain": 0.0,
    "OrderAmountHikeFromlastYear": 15.0,
    "CouponUsed": 1.0,
    "OrderCount": 2.0,
    "DaySinceLastOrder": 3.0,
    "CashbackAmount": 163.76
}

FORM_FEATURES = [
    "Tenure",
    "CashbackAmount",
    "Complain",
    "WarehouseToHome",
    "PreferedOrderCat",
    "DaySinceLastOrder",
    "NumberOfAddress",
    "SatisfactionScore"
]

CATEGORY_OPTIONS = {
    "PreferedOrderCat": sorted(
        df["PreferedOrderCat"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
}

# =====================================
# 5. METRIK EVALUASI MODEL
# =====================================

evaluation_metrics = [
    {"label": "Accuracy", "value": 98.67},
    {"label": "Precision", "value": 96.79},
    {"label": "Recall", "value": 95.26},
    {"label": "F1-Score", "value": 96.02},
    {"label": "ROC-AUC", "value": 99.93}
]

# =====================================
# 6. FEATURE IMPORTANCE
# =====================================

def get_feature_importance():

    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]

    importances = classifier.feature_importances_
    transformed_names = preprocessor.get_feature_names_out()

    importance_dict = {}

    for feature in FEATURES:

        total_importance = 0

        for name, value in zip(transformed_names, importances):

            original_name = str(name).split("__", 1)[-1]

            if (
                original_name == feature
                or original_name.startswith(feature + "_")
            ):
                total_importance += float(value)

        importance_dict[feature] = total_importance

    sorted_importance = sorted(
        importance_dict.items(),
        key=lambda item: item[1],
        reverse=True
    )

    top_features = sorted_importance[:8]

    return (
        [item[0] for item in top_features],
        [round(item[1], 6) for item in top_features]
    )

# =====================================
# 7. DASHBOARD
# =====================================

@app.route("/")
def dashboard():

    # Ringkasan pelanggan
    total = len(df)

    churn = int((df["Churn"] == 1).sum())
    non_churn = int((df["Churn"] == 0).sum())

    churn_rate = (
        round(churn / total * 100, 2)
        if total else 0
    )

    # Informasi dataset
    total_features = len(FEATURES)

    missing_values = int(
        df[FEATURES].isnull().sum().sum()
    )

    # Grafik churn berdasarkan tenure
    tenure_df = df[["Tenure", "Churn"]].dropna().copy()

    tenure_df["Kelompok"] = pd.cut(
        tenure_df["Tenure"],
        bins=[-1, 6, 12, 24, float("inf")],
        labels=[
            "0–6 Bulan",
            "7–12 Bulan",
            "13–24 Bulan",
            ">24 Bulan"
        ]
    )

    # Hitung total pelanggan dan pelanggan churn
    tenure_summary = (
        tenure_df.groupby("Kelompok", observed=False)
        .agg(
            total_pelanggan=("Churn", "count"),
            jumlah_churn=("Churn", "sum"),
            churn_rate=("Churn", "mean")
        )
    )

    # Ubah churn rate menjadi persentase
    tenure_summary["churn_rate"] = (
        tenure_summary["churn_rate"] * 100
    ).round(2)

    return render_template(
        "dashboard.html",

        # KPI
        total=total,
        churn=churn,
        non_churn=non_churn,
        churn_rate=churn_rate,

        # Grafik tenure
        tenure_labels=tenure_summary.index.astype(str).tolist(),
        tenure_values=tenure_summary["churn_rate"].fillna(0).tolist(),
        tenure_churn_counts=tenure_summary["jumlah_churn"].fillna(0).astype(int).tolist(),
        tenure_total_counts=tenure_summary["total_pelanggan"].fillna(0).astype(int).tolist(),

        # Evaluasi model
        evaluation_metrics=evaluation_metrics,

        # Informasi dataset
        total_features=total_features,
        missing_values=missing_values,

        # Informasi algoritma
        model_name="Random Forest Classifier",
        sampling="Random Over Sampling"
    )

# =====================================
# 8. HALAMAN PREDICTION
# =====================================

@app.route("/prediction")
def prediction():

    return render_template(
        "prediction.html",
        defaults=DEFAULT_VALUES,
        form_features=FORM_FEATURES,
        category_options=CATEGORY_OPTIONS
    )

# =====================================
# 9. PROSES PREDIKSI
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    values = DEFAULT_VALUES.copy()

    try:
        for feature in FORM_FEATURES:

            value = request.form.get(feature)

            if value is None or value == "":
                return "Semua input harus diisi.", 400

            if feature == "PreferedOrderCat":
                values[feature] = value
            else:
                values[feature] = float(value)

        input_df = pd.DataFrame(
            [[values[col] for col in FEATURES]],
            columns=FEATURES
        )

        prediction_value = model.predict(input_df)[0]

        classifier = model.named_steps["classifier"]
        classes = list(classifier.classes_)

        probability = 0

        if hasattr(model, "predict_proba") and 1 in classes:

            probabilities = model.predict_proba(input_df)[0]

            probability = (
                probabilities[classes.index(1)] * 100
            )

        result = (
            "Berisiko Churn"
            if prediction_value == 1
            else "Tidak Berisiko Churn"
        )

        return render_template(
            "result.html",
            result=result,
            probability=round(float(probability), 2)
        )

    except Exception as e:
        return f"Terjadi kesalahan prediksi: {e}", 500

# =====================================
# 10. ANALISIS TAMBAHAN
# =====================================

@app.route("/analysis")
def analysis():

    categorical_features = [
        "Complain",
        "PreferredLoginDevice",
        "PreferredPaymentMode",
        "PreferedOrderCat",
        "MaritalStatus"
    ]

    category_analysis = {}

    for col in categorical_features:

        result = (
            df.groupby(col, dropna=False)["Churn"]
            .mean()
            .mul(100)
            .round(2)
        )

        if col == "Complain":

            labels = [
                "Tidak Mengeluh" if x == 0
                else "Mengeluh" if x == 1
                else str(x)
                for x in result.index
            ]

        else:

            labels = [
                str(x) if pd.notna(x)
                else "Tidak diketahui"
                for x in result.index
            ]

        category_analysis[col] = {
            "labels": labels,
            "values": result.tolist()
        }

    # Feature Importance
    importance_labels, importance_values = get_feature_importance()

    return render_template(
        "analysis.html",
        category_analysis=category_analysis,
        importance_labels=importance_labels,
        importance_values=importance_values
    )

# =====================================
# 11. JALANKAN APLIKASI
# =====================================

if __name__ == "__main__":
    app.run(debug=True)
