from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "ml_featured.csv"
CLF_PATH = BASE_DIR / "models" / "classification_model.joblib"
REG_PATH = BASE_DIR / "models" / "regression_model.joblib"
CFG_PATH = BASE_DIR / "models" / "feature_config.joblib"

app = Flask(__name__)

feature_cfg = joblib.load(CFG_PATH)
clf_model = joblib.load(CLF_PATH)
reg_model = joblib.load(REG_PATH)
raw_feature_cols = feature_cfg["numerical_features"] + feature_cfg["categorical_features"]

df = pd.read_csv(DATA_PATH)
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

crops = sorted(df["crop"].dropna().unique().tolist())
cities = sorted(df["city"].dropna().unique().tolist())


def get_history(crop, city, limit=30):
    sub = df[(df["crop"] == crop) & (df["city"] == city)]
    if sub.empty:
        sub = df[df["crop"] == crop]
    sub = sub.tail(limit)

    if "date" in sub.columns:
        dates = sub["date"].dt.strftime("%Y-%m-%d").tolist()
    else:
        dates = [str(i) for i in range(len(sub))]

    prices = sub["price_pkr_per_100kg"].round(2).tolist()
    return sub, dates, prices


@app.route("/", methods=["GET", "POST"])
def home():
    selected_crop = crops[0] if crops else ""
    selected_city = cities[0] if cities else ""
    result = None
    error = None
    chart_dates = []
    chart_prices = []

    if request.method == "POST":
        selected_crop = request.form.get("crop", selected_crop)
        selected_city = request.form.get("city", selected_city)

        try:
            sub, chart_dates, chart_prices = get_history(selected_crop, selected_city)
            if sub.empty:
                error = f"No data found for {selected_crop} in {selected_city}."
            else:
                latest_row = sub.tail(1)
                X_input = latest_row[raw_feature_cols]

                current_price = float(latest_row["price_pkr_per_100kg"].iloc[0])
                predicted_price = float(reg_model.predict(X_input)[0])
                spike_label = int(clf_model.predict(X_input)[0])
                spike_prob = round(float(clf_model.predict_proba(X_input)[0][1]) * 100, 1)
                pct_change = round(((predicted_price - current_price) / current_price) * 100, 2)

                result = {
                    "current_price": round(current_price, 2),
                    "predicted_price": round(predicted_price, 2),
                    "pct_change": pct_change,
                    "spike_label": spike_label,
                    "spike_prob": spike_prob,
                    "variant": str(latest_row["variant"].iloc[0]) if "variant" in latest_row.columns else "",
                }
        except Exception as exc:
            error = f"Prediction error: {exc}"

    return render_template(
        "index.html",
        crops=crops,
        cities=cities,
        selected_crop=selected_crop,
        selected_city=selected_city,
        result=result,
        error=error,
        chart_dates=chart_dates,
        chart_prices=chart_prices,
    )


if __name__ == "__main__":
    app.run(debug=True)