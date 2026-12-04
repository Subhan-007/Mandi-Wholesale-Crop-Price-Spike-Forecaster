import ast
from datetime import date, timedelta
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "ml_featured.csv"
CLF_PATH = BASE_DIR / "models" / "classification_model.joblib"
REG_PATH = BASE_DIR / "models" / "regression_model.joblib"
CFG_PATH = BASE_DIR / "models" / "feature_config.joblib"

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer",
    7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Autumn", 11: "Autumn",
}

PUNJAB_CITY_COORDS = {
    "Attock": (33.7660, 72.3609),
    "Bahawalnagar": (29.9987, 73.2536),
    "Bahawalpur": (29.3544, 71.6911),
    "Bhakkar": (31.6333, 71.0667),
    "Chakwal": (32.9328, 72.8630),
    "Chiniot": (31.7200, 72.9789),
    "Dera Ghazi Khan": (30.0489, 70.6455),
    "Faisalabad": (31.4504, 73.1350),
    "Gujranwala": (32.1877, 74.1945),
    "Gujrat": (32.5731, 74.0789),
    "Hafizabad": (32.0709, 73.6880),
    "Jhang": (31.2781, 72.3317),
    "Jhelum": (32.9425, 73.7257),
    "Kasur": (31.1179, 74.4408),
    "Khanewal": (30.3017, 71.9321),
    "Khushab": (32.2967, 72.3525),
    "Lahore": (31.5204, 74.3587),
    "Layyah": (30.9693, 70.9428),
    "Lodhran": (29.5467, 71.6333),
    "Mandi Bahauddin": (32.5861, 73.4917),
    "Mianwali": (32.5839, 71.5370),
    "Multan": (30.1575, 71.5249),
    "Muzaffargarh": (30.0736, 71.1805),
    "Nankana Sahib": (31.4492, 73.7125),
    "Narowal": (32.1020, 74.8730),
    "Okara": (30.8138, 73.4534),
    "Pakpattan": (30.3431, 73.3894),
    "Rahim Yar Khan": (28.4212, 70.2989),
    "Rajanpur": (29.1044, 70.3301),
    "Rawalpindi": (33.5651, 73.0169),
    "Sahiwal": (30.6682, 73.1114),
    "Sargodha": (32.0740, 72.6861),
    "Sheikhupura": (31.7167, 73.9850),
    "Sialkot": (32.4945, 74.5229),
    "Toba Tek Singh": (30.9709, 72.4826),
    "Vehari": (30.0452, 72.3489),
}


def load_add_features():
    """Safely extracts add_features from scripts/09_feature_engineering.py without side effects."""
    script_path = BASE_DIR / "scripts" / "09_feature_engineering.py"
    if not script_path.exists():
        return None
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "add_features":
            fn_code = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            ns = {"pd": pd, "np": np, "SEASON_MAP": SEASON_MAP}
            exec(fn_code, ns)
            return ns.get("add_features")
    return None


def load_project_config():
    """Safely reads constant dictionaries/URLs from scripts/config.py if available."""
    cfg_file = BASE_DIR / "scripts" / "config.py"
    if not cfg_file.exists():
        return {}
    try:
        src = cfg_file.read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    code_chunk = ast.unparse(node)
                    exec(code_chunk, {}, ns)
                except Exception:
                    continue
        return ns
    except Exception:
        return {}


PROJECT_CFG = load_project_config()


def get_city_coords(city: str):
    """Finds (lat, lon) for a city from scripts/config.py or the built-in Punjab coordinate map."""
    for val in PROJECT_CFG.values():
        if isinstance(val, dict) and city in val and isinstance(val[city], dict):
            lat = val[city].get("lat")
            lon = val[city].get("lon")
            if lat is not None and lon is not None:
                return float(lat), float(lon)
    for k, coords in PUNJAB_CITY_COORDS.items():
        if k.lower() == city.strip().lower():
            return coords
    return None, None


def try_fetch_live_weather(city: str) -> pd.DataFrame | None:
    """Fetches the last 14 days of live weather from Open-Meteo without blocking retries."""
    lat, lon = get_city_coords(city)
    if lat is None or lon is None:
        return None
    try:
        import requests
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "past_days": 14,
            "forecast_days": 1,
            "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum",
            "timezone": "Asia/Karachi",
        }
        resp = requests.get(url, params=params, timeout=4)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})
        times = daily.get("time", [])
        if not times:
            return None
        w_df = pd.DataFrame({
            "date": pd.to_datetime(times),
            "temp_max_c": daily.get("temperature_2m_max"),
            "temp_min_c": daily.get("temperature_2m_min"),
            "temp_mean_c": daily.get("temperature_2m_mean"),
            "rain_mm": daily.get("precipitation_sum"),
        })
        w_df = w_df.dropna(subset=["temp_mean_c", "rain_mm"]).sort_values("date")
        return w_df if not w_df.empty else None
    except Exception:
        return None


def try_fetch_live_amis(crop: str, city: str) -> pd.DataFrame | None:
    """Fetches recent wholesale prices from AMIS Punjab using CROP_IDS and CITY_IDS."""
    try:
        import sys
        import requests
        import importlib.util

        scripts_dir = str(BASE_DIR / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)

        import scripts.config as cfg

        scrape_path = BASE_DIR / "scripts" / "02_scrape_amis.py"
        if not scrape_path.exists():
            return None

        city_id = getattr(cfg, "CITY_IDS", {}).get(city)
        variants = getattr(cfg, "CROP_IDS", {}).get(crop, [])
        if not city_id or not variants:
            return None

        spec = importlib.util.spec_from_file_location("amis_scraper", scrape_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.REQUEST_TIMEOUT_SEC = 10

        end_d = date.today()
        start_d = end_d - timedelta(days=21)
        all_rows = []

        with requests.Session() as sess:
            for _, c_id in variants:
                csv_text = mod.fetch_csv(sess, str(c_id), str(city_id), start_d, end_d)
                _, rows = mod.parse_export_csv(csv_text)
                for d, p in rows:
                    if p is not None:
                        all_rows.append((pd.to_datetime(d), float(p)))

        if not all_rows:
            return None

        df_amis = pd.DataFrame(all_rows, columns=["date", "price_pkr_per_100kg"])
        df_amis = df_amis.groupby("date", as_index=False)["price_pkr_per_100kg"].mean()
        return df_amis.sort_values("date").reset_index(drop=True)
    except Exception:
        return None


app = Flask(__name__)

feature_cfg = joblib.load(CFG_PATH)
clf_model = joblib.load(CLF_PATH)
reg_model = joblib.load(REG_PATH)
add_features_fn = load_add_features()

raw_feature_cols = list(feature_cfg["numerical_features"]) + list(feature_cfg["categorical_features"])

df = pd.read_csv(DATA_PATH)
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

crops = sorted(df["crop"].dropna().unique().tolist()) if "crop" in df.columns else []
cities = sorted(df["city"].dropna().unique().tolist()) if "city" in df.columns else []


def get_history(crop: str, city: str, limit: int = 30):
    sub = df[(df["crop"] == crop) & (df["city"] == city)].copy()
    if sub.empty:
        sub = df[df["crop"] == crop].copy()
    sub = sub.dropna(subset=["price_pkr_per_100kg"]).sort_values("date").copy()

    live_amis = try_fetch_live_amis(crop, city)
    if live_amis is not None and not live_amis.empty and "date" in sub.columns:
        hist_part = sub[["date", "price_pkr_per_100kg"]].copy()
        live_part = live_amis[["date", "price_pkr_per_100kg"]].copy()
        combined = (
            pd.concat([hist_part, live_part], ignore_index=True)
            .dropna(subset=["price_pkr_per_100kg"])
            .sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
            .tail(limit)
        )
        dates = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d").tolist()
        prices = [float(round(val, 2)) for val in combined["price_pkr_per_100kg"].tolist()]
        return sub.tail(limit), dates, prices

    tail_sub = sub.tail(limit).copy()
    if "date" in tail_sub.columns:
        dates = tail_sub["date"].dt.strftime("%Y-%m-%d").tolist()
    else:
        dates = [str(i) for i in range(len(tail_sub))]

    prices = [float(round(val, 2)) for val in tail_sub["price_pkr_per_100kg"].tolist()]
    return tail_sub, dates, prices


def prepare_feature_row(crop: str, city: str, hist_df: pd.DataFrame):
    """
    Combines live AMIS prices (if reachable) and live Open-Meteo weather with recent
    historical context, runs add_features(), and falls back cleanly to ml_featured.csv
    if live data is unavailable or incomplete.
    """
    exact = df[(df["crop"] == crop) & (df["city"] == city)].sort_values("date").tail(45).copy()
    work_df = exact if not exact.empty else hist_df.sort_values("date").tail(45).copy()

    if work_df.empty:
        raise ValueError(f"No historical rows available for {crop} in {city}.")

    live_amis = try_fetch_live_amis(crop, city)
    live_weather = try_fetch_live_weather(city)

    got_live_amis = False
    got_live_weather = False

    if live_amis is not None and not live_amis.empty and "date" in work_df.columns:
        last_hist_date = work_df["date"].max()
        newer = live_amis[live_amis["date"] > last_hist_date].copy()
        if not newer.empty:
            template_row = work_df.iloc[-1].to_dict()
            new_rows = []
            for _, r in newer.iterrows():
                row_dict = dict(template_row)
                row_dict["date"] = r["date"]
                row_dict["price_pkr_per_100kg"] = r["price_pkr_per_100kg"]
                new_rows.append(row_dict)
            work_df = pd.concat([work_df, pd.DataFrame(new_rows)], ignore_index=True)
            got_live_amis = True

    if live_weather is not None and not live_weather.empty:
        w_indexed = live_weather.set_index("date")
        for col in ("temp_max_c", "temp_min_c", "temp_mean_c", "rain_mm"):
            if col in work_df.columns and col in w_indexed.columns:
                mapped = work_df["date"].map(w_indexed[col])
                work_df[col] = mapped.combine_first(work_df[col])

        latest_w = live_weather.iloc[-1]
        for col in ("temp_max_c", "temp_min_c", "temp_mean_c", "rain_mm"):
            if col in work_df.columns and pd.notna(latest_w[col]):
                work_df.iloc[-1, work_df.columns.get_loc(col)] = float(latest_w[col])

        if "rain_mm" in live_weather.columns:
            work_df.iloc[-1, work_df.columns.get_loc("rain_7d_mm")] = round(float(live_weather["rain_mm"].tail(7).sum()), 2)
            work_df.iloc[-1, work_df.columns.get_loc("rain_14d_mm")] = round(float(live_weather["rain_mm"].tail(14).sum()), 2)
        if "temp_mean_c" in live_weather.columns:
            work_df.iloc[-1, work_df.columns.get_loc("temp_mean_7d_c")] = round(float(live_weather["temp_mean_c"].tail(7).mean()), 2)
        if "temp_max_c" in live_weather.columns:
            work_df.iloc[-1, work_df.columns.get_loc("heat_day")] = int(float(latest_w["temp_max_c"]) >= 38.0)
        got_live_weather = True

    if add_features_fn is not None:
        try:
            if "date" in work_df.columns:
                work_df["month"] = pd.to_datetime(work_df["date"]).dt.month
                work_df["day_of_week"] = pd.to_datetime(work_df["date"]).dt.dayofweek
                work_df["day_of_year"] = pd.to_datetime(work_df["date"]).dt.dayofyear
            if "price_vs_city_median" not in work_df.columns:
                city_med = df[df["city"] == city]["price_pkr_per_100kg"].median()
                work_df["price_vs_city_median"] = (
                    work_df["price_pkr_per_100kg"] / city_med if pd.notna(city_med) and city_med else 1.0
                )

            featured_df = add_features_fn(work_df.copy())
            featured_df = featured_df.ffill()

            missing_cols = [c for c in raw_feature_cols if c not in featured_df.columns]
            if not missing_cols:
                candidate = featured_df[raw_feature_cols].tail(1)
                if not candidate.isna().any().any():
                    if got_live_amis and got_live_weather:
                        status = "Live AMIS + Live Weather (Features Calculated)"
                    elif got_live_weather:
                        status = "Live Weather + AMIS Series (Features Calculated)"
                    elif got_live_amis:
                        status = "Live AMIS + Cached Weather (Features Calculated)"
                    else:
                        status = "Calculated Features (Cached Series — Live Endpoints Unreachable)"
                    return featured_df.tail(1), candidate, status
        except Exception:
            pass

    valid_pool = exact if not exact.empty else hist_df
    valid_rows = valid_pool.dropna(subset=[c for c in raw_feature_cols if c in valid_pool.columns])
    if valid_rows.empty:
        valid_rows = df.dropna(subset=[c for c in raw_feature_cols if c in df.columns])
    if valid_rows.empty:
        raise ValueError("No complete feature row found in ml_featured.csv.")

    fallback_row = valid_rows.tail(1)
    return fallback_row, fallback_row[raw_feature_cols], "Fallback: Cached Dataset (Live Unavailable)"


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
                latest_row, X_input, data_source = prepare_feature_row(selected_crop, selected_city, sub)

                current_price = float(latest_row["price_pkr_per_100kg"].iloc[0])
                predicted_price = float(reg_model.predict(X_input)[0])
                spike_label = int(clf_model.predict(X_input)[0])
                spike_prob = round(float(clf_model.predict_proba(X_input)[0][1]) * 100, 1)
                price_diff = round(predicted_price - current_price, 2)
                pct_change = round(((predicted_price - current_price) / current_price) * 100, 2)
                as_of_date = (
                    pd.to_datetime(latest_row["date"].iloc[0]).strftime("%Y-%m-%d")
                    if "date" in latest_row.columns and pd.notna(latest_row["date"].iloc[0])
                    else ""
                )

                result = {
                    "current_price": round(current_price, 2),
                    "predicted_price": round(predicted_price, 2),
                    "price_diff": price_diff,
                    "pct_change": pct_change,
                    "as_of_date": as_of_date,
                    "spike_label": spike_label,
                    "spike_prob": spike_prob,
                    "data_source": data_source,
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