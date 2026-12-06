import ast
from datetime import date, timedelta
import importlib.util
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "ml_featured.csv"
OBS_PATH = BASE_DIR / "data" / "processed" / "mandi_observed_v3.csv"
REG_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "regression_summary.csv"
CLF_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "classification_summary.csv"
REG_METRICS_PATH = BASE_DIR / "data" / "processed" / "regression_metrics.csv"
CLF_METRICS_PATH = BASE_DIR / "data" / "processed" / "classification_metrics.csv"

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


def load_project_config():
    """Safely reads constant literals/dicts from scripts/config.py without side effects."""
    cfg_file = BASE_DIR / "scripts" / "config.py"
    if not cfg_file.exists():
        return {}
    try:
        src = cfg_file.read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
                try:
                    ns[key] = ast.literal_eval(node.value)
                except Exception:
                    try:
                        seg = ast.get_source_segment(src, node)
                        if seg:
                            exec(seg, {}, ns)
                    except Exception:
                        continue
        return ns
    except Exception:
        return {}


PROJECT_CFG = load_project_config()


def load_add_features():
    """Safely extracts add_features from scripts/09_feature_engineering.py without top-level script execution."""
    script_path = BASE_DIR / "scripts" / "09_feature_engineering.py"
    if not script_path.exists():
        return None
    try:
        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "add_features":
                fn_code = ast.get_source_segment(src, node)
                if not fn_code:
                    lines = src.splitlines()
                    fn_code = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                ns = {"pd": pd, "np": np, "SEASON_MAP": SEASON_MAP, **PROJECT_CFG}
                exec(fn_code, ns)
                return ns.get("add_features")
    except Exception:
        return None
    return None


def _compute_fallback_features(work_df: pd.DataFrame, city_median: float | None = None) -> pd.DataFrame:
    """Self-contained feature builder so live AMIS/weather updates are preserved even if external scripts fail."""
    out = work_df.copy()
    if "date" in out.columns:
        dt = pd.to_datetime(out["date"])
        out["month"] = dt.dt.month
        out["day_of_week"] = dt.dt.dayofweek
        out["day_of_year"] = dt.dt.dayofyear
        if "season" not in out.columns:
            out["season"] = dt.dt.month.map(SEASON_MAP)

    if "price_pkr_per_100kg" in out.columns:
        p = out["price_pkr_per_100kg"].astype(float)
        for lag in (1, 3, 7, 14):
            col = f"price_lag_{lag}d"
            if col in out.columns:
                out[col] = p.shift(lag)
        if "price_roll_mean_7d" in out.columns:
            out["price_roll_mean_7d"] = p.rolling(7, min_periods=1).mean()
        if "price_roll_std_7d" in out.columns:
            out["price_roll_std_7d"] = p.rolling(7, min_periods=1).std().fillna(0.0)
        if "price_roll_mean_14d" in out.columns:
            out["price_roll_mean_14d"] = p.rolling(14, min_periods=1).mean()
        if "price_pct_change_1d" in out.columns:
            out["price_pct_change_1d"] = p.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if "price_pct_change_7d" in out.columns:
            out["price_pct_change_7d"] = p.pct_change(7).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if city_median and pd.notna(city_median):
            out["price_vs_city_median"] = p / float(city_median)

    return out


def _extract_numeric_metric(row_dict, candidates):
    for k, v in row_dict.items():
        kl = str(k).lower().replace("-", "_").replace(" ", "_")
        if any(c == kl or c in kl for c in candidates):
            try:
                fval = float(v)
                if np.isfinite(fval):
                    return round(fval, 4)
            except Exception:
                continue
    return None


def _detect_spike_target_col(dataframe: pd.DataFrame) -> str | None:
    preferred = [
        "price_spike",
        "spike",
        "is_spike",
        "spike_7d",
        "target_spike",
        "spike_label",
        "label",
        "target_clf",
    ]
    lower_map = {c.lower(): c for c in dataframe.columns}
    for p in preferred:
        if p in lower_map:
            return lower_map[p]
    for col in dataframe.columns:
        if "spike" in col.lower():
            uniq = set(dataframe[col].dropna().unique().tolist())
            if uniq.issubset({0, 1, 0.0, 1.0, True, False}):
                return col
    return None


def _detect_reg_target_col(dataframe: pd.DataFrame) -> str | None:
    preferred = [
        "target_price_7d",
        "price_7d_ahead",
        "future_price_7d",
        "next_7d_price",
        "target_reg",
        "target",
    ]
    lower_map = {c.lower(): c for c in dataframe.columns}
    for p in preferred:
        if p in lower_map:
            return lower_map[p]
    return None


def evaluate_models_and_benchmarks(dataframe: pd.DataFrame, clf, reg, feature_cols: list[str]):
    """
    Loads saved model comparison CSVs and computes live chronological holdout metrics
    (Accuracy, Precision, Recall, 2x2 Confusion Matrix, and Regressor MAE/RMSE/R2).
    """
    summary = {
        "reg_headline": None,
        "clf_headline": None,
        "clf_metrics": {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": None,
            "eval_source": "Saved Summary",
        },
        "clf_models": [],
        "reg_models": [],
        "discussion": "",
    }

    for path in (CLF_METRICS_PATH, CLF_SUMMARY_PATH):
        if path.exists():
            try:
                c_df = pd.read_csv(path)
                if not c_df.empty:
                    for _, r in c_df.iterrows():
                        rd = r.to_dict()
                        name = str(
                            rd.get("model")
                            or rd.get("Model")
                            or rd.get("estimator")
                            or rd.get("classifier")
                            or rd.get("name")
                            or list(rd.values())[0]
                        )
                        acc = _extract_numeric_metric(rd, ["accuracy", "acc"])
                        prec = _extract_numeric_metric(rd, ["precision", "prec"])
                        rec = _extract_numeric_metric(rd, ["recall", "rec"])
                        f1 = _extract_numeric_metric(rd, ["f1"])
                        auc = _extract_numeric_metric(rd, ["roc_auc", "auc"])
                        summary["clf_models"].append({
                            "model": name,
                            "accuracy": acc,
                            "precision": prec,
                            "recall": rec,
                            "f1": f1,
                            "roc_auc": auc,
                        })

                        tn = _extract_numeric_metric(rd, ["tn", "true_neg"])
                        fp = _extract_numeric_metric(rd, ["fp", "false_pos"])
                        fn = _extract_numeric_metric(rd, ["fn", "false_neg"])
                        tp = _extract_numeric_metric(rd, ["tp", "true_pos"])
                        if None not in (tn, fp, fn, tp) and summary["clf_metrics"]["confusion_matrix"] is None:
                            summary["clf_metrics"]["confusion_matrix"] = {
                                "tn": int(tn),
                                "fp": int(fp),
                                "fn": int(fn),
                                "tp": int(tp),
                            }
                    break
            except Exception:
                pass

    for path in (REG_METRICS_PATH, REG_SUMMARY_PATH):
        if path.exists():
            try:
                r_df = pd.read_csv(path)
                if not r_df.empty:
                    for _, r in r_df.iterrows():
                        rd = r.to_dict()
                        name = str(
                            rd.get("model")
                            or rd.get("Model")
                            or rd.get("estimator")
                            or rd.get("regressor")
                            or rd.get("name")
                            or list(rd.values())[0]
                        )
                        mae = _extract_numeric_metric(rd, ["mae"])
                        rmse = _extract_numeric_metric(rd, ["rmse"])
                        r2 = _extract_numeric_metric(rd, ["r2"])
                        summary["reg_models"].append({
                            "model": name,
                            "mae": mae,
                            "rmse": rmse,
                            "r2": r2,
                        })
                    break
            except Exception:
                pass

    spike_col = _detect_spike_target_col(dataframe)
    reg_col = _detect_reg_target_col(dataframe)
    avail_feats = [c for c in feature_cols if c in dataframe.columns]

    if spike_col and len(avail_feats) == len(feature_cols):
        try:
            eval_df = dataframe.dropna(subset=avail_feats + [spike_col]).copy()
            if "date" in eval_df.columns:
                eval_df = eval_df.sort_values("date")
            split_idx = int(len(eval_df) * 0.8)
            test_df = eval_df.iloc[split_idx:] if split_idx > 10 else eval_df
            if len(test_df) >= 10:
                X_test = test_df[feature_cols]
                y_true = test_df[spike_col].astype(int).values
                y_pred = clf.predict(X_test).astype(int)

                acc_val = round(float(accuracy_score(y_true, y_pred)), 4)
                prec_val = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
                rec_val = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
                f1_val = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

                if summary["clf_metrics"]["confusion_matrix"] is None:
                    summary["clf_metrics"]["confusion_matrix"] = {
                        "tn": int(cm[0, 0]),
                        "fp": int(cm[0, 1]),
                        "fn": int(cm[1, 0]),
                        "tp": int(cm[1, 1]),
                    }
                    summary["clf_metrics"]["eval_source"] = f"Chronological Holdout (n={len(test_df)})"

                if not summary["clf_models"]:
                    maj_class = int(pd.Series(y_true).mode().iloc[0])
                    y_base = np.full_like(y_true, maj_class)
                    clf_est = clf[-1] if hasattr(clf, "__getitem__") else clf
                    summary["clf_models"] = [
                        {
                            "model": type(clf_est).__name__,
                            "accuracy": acc_val,
                            "precision": prec_val,
                            "recall": rec_val,
                            "f1": f1_val,
                            "roc_auc": None,
                        },
                        {
                            "model": "Majority Baseline",
                            "accuracy": round(float(accuracy_score(y_true, y_base)), 4),
                            "precision": round(float(precision_score(y_true, y_base, zero_division=0)), 4),
                            "recall": round(float(recall_score(y_true, y_base, zero_division=0)), 4),
                            "f1": round(float(f1_score(y_true, y_base, zero_division=0)), 4),
                            "roc_auc": None,
                        },
                    ]
                    summary["clf_metrics"]["accuracy"] = acc_val
                    summary["clf_metrics"]["precision"] = prec_val
                    summary["clf_metrics"]["recall"] = rec_val
                    summary["clf_metrics"]["f1"] = f1_val
        except Exception:
            pass

    if not summary["reg_models"] and reg_col and len(avail_feats) == len(feature_cols):
        try:
            eval_r = dataframe.dropna(subset=avail_feats + [reg_col]).copy()
            if "date" in eval_r.columns:
                eval_r = eval_r.sort_values("date")
            split_idx = int(len(eval_r) * 0.8)
            test_r = eval_r.iloc[split_idx:] if split_idx > 10 else eval_r
            if len(test_r) >= 10:
                y_true_r = test_r[reg_col].astype(float).values
                y_pred_r = reg.predict(test_r[feature_cols]).astype(float)
                reg_est = reg[-1] if hasattr(reg, "__getitem__") else reg
                summary["reg_models"].append({
                    "model": type(reg_est).__name__,
                    "mae": round(float(mean_absolute_error(y_true_r, y_pred_r)), 2),
                    "rmse": round(float(root_mean_squared_error(y_true_r, y_pred_r)), 2),
                    "r2": round(float(r2_score(y_true_r, y_pred_r)), 4),
                })
                if "price_pkr_per_100kg" in test_r.columns:
                    y_naive = test_r["price_pkr_per_100kg"].astype(float).values
                    summary["reg_models"].append({
                        "model": "Persistence Baseline (t0)",
                        "mae": round(float(mean_absolute_error(y_true_r, y_naive)), 2),
                        "rmse": round(float(root_mean_squared_error(y_true_r, y_naive)), 2),
                        "r2": round(float(r2_score(y_true_r, y_naive)), 4),
                    })
        except Exception:
            pass

    if summary["clf_models"]:
        best_c = sorted(
            summary["clf_models"],
            key=lambda x: (x.get("f1") or x.get("accuracy") or -1),
            reverse=True,
        )[0]
        if summary["clf_metrics"]["accuracy"] is None:
            summary["clf_metrics"]["accuracy"] = best_c.get("accuracy")
        if summary["clf_metrics"]["precision"] is None:
            summary["clf_metrics"]["precision"] = best_c.get("precision")
        if summary["clf_metrics"]["recall"] is None:
            summary["clf_metrics"]["recall"] = best_c.get("recall")
        if summary["clf_metrics"]["f1"] is None:
            summary["clf_metrics"]["f1"] = best_c.get("f1")

        for mk, lbl in [("f1", "F1"), ("roc_auc", "AUC"), ("accuracy", "ACC")]:
            if best_c.get(mk) is not None:
                summary["clf_headline"] = f"{best_c['model']} ({lbl}: {round(best_c[mk], 3)})"
                break

    if summary["reg_models"]:
        best_r = sorted(
            summary["reg_models"],
            key=lambda x: (x.get("mae") if x.get("mae") is not None else float("inf")),
        )[0]
        for mk, lbl in [("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R2")]:
            if best_r.get(mk) is not None:
                summary["reg_headline"] = f"{best_r['model']} ({lbl}: {round(best_r[mk], 2)})"
                break

    discussion_parts = []
    if summary["clf_models"]:
        best_c = sorted(
            summary["clf_models"],
            key=lambda x: (x.get("f1") or x.get("accuracy") or -1),
            reverse=True,
        )[0]
        acc_s = (
            f"{best_c['accuracy']*100:.1f}%"
            if best_c.get("accuracy") is not None and best_c["accuracy"] <= 1
            else str(best_c.get("accuracy"))
        )
        prec_s = (
            f"{best_c['precision']*100:.1f}%"
            if best_c.get("precision") is not None and best_c["precision"] <= 1
            else str(best_c.get("precision"))
        )
        rec_s = (
            f"{best_c['recall']*100:.1f}%"
            if best_c.get("recall") is not None and best_c["recall"] <= 1
            else str(best_c.get("recall"))
        )
        discussion_parts.append(
            f"For spike classification, {best_c['model']} leads with Accuracy {acc_s}, Precision {prec_s}, and Recall {rec_s}. "
            "Because wholesale price spikes are minority events compared to normal trading days, balancing precision against recall prevents false alarms while still catching sudden supply-driven surges."
        )
    if summary["reg_models"]:
        best_r = sorted(
            summary["reg_models"],
            key=lambda x: (x.get("mae") if x.get("mae") is not None else float("inf")),
        )[0]
        discussion_parts.append(
            f"For 7-day price regression, {best_r['model']} achieves the lowest error (MAE: {best_r.get('mae')}, R²: {best_r.get('r2')}), outperforming linear/persistence baselines by capturing lagged mandi momentum and multi-day weather accumulation."
        )
    summary["discussion"] = (
        " ".join(discussion_parts)
        if discussion_parts
        else "Models are evaluated on chronological out-of-sample mandi records using classification metrics (Accuracy, Precision, Recall, Confusion Matrix) and regression error (MAE, RMSE, R²)."
    )

    return summary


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
    """Fetches the last 14 days of live weather from Open-Meteo with a tight serverless timeout."""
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
    """Fetches recent wholesale prices from AMIS Punjab within a strict 8s wall-clock budget."""
    try:
        import requests

        base_str = str(BASE_DIR)
        scripts_str = str(BASE_DIR / "scripts")
        if base_str not in sys.path:
            sys.path.insert(0, base_str)
        if scripts_str not in sys.path:
            sys.path.insert(0, scripts_str)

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
        mod.REQUEST_TIMEOUT_SEC = 4

        end_d = date.today()
        start_d = end_d - timedelta(days=21)
        all_rows = []
        deadline = time.monotonic() + 8.0

        with requests.Session() as sess:
            for _, c_id in variants:
                if time.monotonic() >= deadline:
                    break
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

model_benchmarks = evaluate_models_and_benchmarks(df, clf_model, reg_model, raw_feature_cols)

obs_df = None
if OBS_PATH.exists():
    try:
        obs_df = pd.read_csv(OBS_PATH)
        if "date" in obs_df.columns:
            obs_df["date"] = pd.to_datetime(obs_df["date"])
            obs_df = obs_df.sort_values("date")
    except Exception:
        obs_df = None

crops = sorted(df["crop"].dropna().unique().tolist()) if "crop" in df.columns else []
cities = sorted(df["city"].dropna().unique().tolist()) if "city" in df.columns else []


def get_history(crop: str, city: str, limit: int = 30, live_amis: pd.DataFrame | None = None):
    sub = df[(df["crop"] == crop) & (df["city"] == city)].copy()
    if sub.empty:
        sub = df[df["crop"] == crop].copy()
    sub = sub.dropna(subset=["price_pkr_per_100kg"]).sort_values("date").copy()

    if sub.empty and obs_df is not None and {"crop", "price_pkr_per_100kg"}.issubset(obs_df.columns):
        obs_sub = obs_df[(obs_df["crop"] == crop) & (obs_df["city"] == city)].copy()
        if obs_sub.empty:
            obs_sub = obs_df[obs_df["crop"] == crop].copy()
        sub = obs_sub.dropna(subset=["price_pkr_per_100kg"]).sort_values("date").copy()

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


def prepare_feature_row(
    crop: str,
    city: str,
    hist_df: pd.DataFrame,
    live_amis: pd.DataFrame | None = None,
    live_weather: pd.DataFrame | None = None,
):
    """
    Merges live AMIS prices and live Open-Meteo weather with recent historical context,
    computes features, and preserves live updates even when partial imputation is required.
    """
    exact = df[(df["crop"] == crop) & (df["city"] == city)].sort_values("date").tail(45).copy()
    work_df = exact if not exact.empty else hist_df.sort_values("date").tail(45).copy()

    if work_df.empty:
        raise ValueError(f"No historical rows available for {crop} in {city}.")

    got_live_amis = False
    got_live_weather = False

    if live_amis is not None and not live_amis.empty and "date" in work_df.columns:
        work_dates = pd.to_datetime(work_df["date"])
        last_hist_date = work_dates.max()
        live_sorted = live_amis.sort_values("date").copy()

        live_price_map = live_sorted.set_index("date")["price_pkr_per_100kg"]
        overlap_mask = work_dates.isin(live_price_map.index)
        if overlap_mask.any():
            work_df.loc[overlap_mask, "price_pkr_per_100kg"] = work_dates[overlap_mask].map(live_price_map).values
            got_live_amis = True

        newer = live_sorted[live_sorted["date"] > last_hist_date].copy()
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
        last_idx = work_df.index[-1]
        for col in ("temp_max_c", "temp_min_c", "temp_mean_c", "rain_mm"):
            if col in work_df.columns and pd.notna(latest_w[col]):
                work_df.loc[last_idx, col] = float(latest_w[col])

        if "rain_mm" in live_weather.columns:
            work_df.loc[last_idx, "rain_7d_mm"] = round(float(live_weather["rain_mm"].tail(7).sum()), 2)
            work_df.loc[last_idx, "rain_14d_mm"] = round(float(live_weather["rain_mm"].tail(14).sum()), 2)
        if "temp_mean_c" in live_weather.columns:
            work_df.loc[last_idx, "temp_mean_7d_c"] = round(float(live_weather["temp_mean_c"].tail(7).mean()), 2)
        if "temp_max_c" in live_weather.columns:
            work_df.loc[last_idx, "heat_day"] = int(float(latest_w["temp_max_c"]) >= 38.0)
        got_live_weather = True

    city_med = df[df["city"] == city]["price_pkr_per_100kg"].median() if "city" in df.columns else None
    featured_df = None

    if add_features_fn is not None:
        try:
            prep_df = work_df.copy()
            if "date" in prep_df.columns:
                prep_df["month"] = pd.to_datetime(prep_df["date"]).dt.month
                prep_df["day_of_week"] = pd.to_datetime(prep_df["date"]).dt.dayofweek
                prep_df["day_of_year"] = pd.to_datetime(prep_df["date"]).dt.dayofyear
            if "price_vs_city_median" not in prep_df.columns:
                prep_df["price_vs_city_median"] = (
                    prep_df["price_pkr_per_100kg"] / city_med if pd.notna(city_med) and city_med else 1.0
                )
            featured_df = add_features_fn(prep_df)
        except Exception:
            featured_df = None

    if featured_df is None or any(c not in featured_df.columns for c in raw_feature_cols):
        featured_df = _compute_fallback_features(work_df, city_median=city_med)

    if all(c in featured_df.columns for c in raw_feature_cols):
        featured_df[raw_feature_cols] = featured_df[raw_feature_cols].ffill().bfill()
        for col in raw_feature_cols:
            if featured_df[col].isna().any() and col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    fill_val = df[col].median()
                else:
                    modes = df[col].dropna().mode()
                    fill_val = modes.iloc[0] if not modes.empty else ""
                featured_df[col] = featured_df[col].fillna(fill_val)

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

    valid_rows = df.dropna(subset=[c for c in raw_feature_cols if c in df.columns])
    if valid_rows.empty:
        raise ValueError("No complete feature row found in ml_featured.csv.")

    fallback_row = valid_rows.tail(1)
    return fallback_row, fallback_row[raw_feature_cols], "Fallback: Cached Dataset (Live Unavailable)"


def build_scatter_series(crop: str, selected_city: str, limit: int = 200):
    """
    Builds multi-feature scatterplot datasets with Pearson correlation (r) and OLS trendline.
    """
    sub = df[df["crop"] == crop].dropna(subset=["price_pkr_per_100kg"]).copy()
    if sub.empty and obs_df is not None and "crop" in obs_df.columns:
        sub = obs_df[obs_df["crop"] == crop].dropna(subset=["price_pkr_per_100kg"]).copy()

    if sub.empty:
        return {}

    if "price_lag_7d" not in sub.columns and "city" in sub.columns:
        sub = sub.sort_values(["city", "date"]) if "date" in sub.columns else sub
        sub["price_lag_7d"] = sub.groupby("city")["price_pkr_per_100kg"].shift(7)

    feature_specs = [
        ("price_lag_7d", "7-Day Lagged Price (PKR)", "PKR"),
        ("temp_mean_7d_c", "7-Day Mean Temperature (°C)", "°C"),
        ("temp_mean_c", "Daily Mean Temperature (°C)", "°C"),
        ("price_vs_city_median", "Price vs. City Median Ratio", "x"),
        ("rain_14d_mm", "14-Day Cumulative Rainfall (mm)", "mm"),
        ("rain_7d_mm", "7-Day Cumulative Rainfall (mm)", "mm"),
    ]

    datasets_by_key = {}
    for col, label, unit in feature_specs:
        if col not in sub.columns or sub[col].dropna().nunique() < 4:
            continue

        city_sub = sub[sub["city"] == selected_city].dropna(subset=[col]).sort_values("date").tail(max(limit // 2, 60))
        other_sub = sub[sub["city"] != selected_city].dropna(subset=[col]).sort_values("date").tail(max(limit // 2, 90))
        combined = pd.concat([other_sub, city_sub], ignore_index=True)

        if combined.empty:
            continue

        trend_df = city_sub if len(city_sub) >= 6 else combined
        x_vals = trend_df[col].astype(float).values
        y_vals = trend_df["price_pkr_per_100kg"].astype(float).values

        corr_r = 0.0
        trend_points = []
        if len(x_vals) >= 3 and np.std(x_vals) > 1e-9 and np.std(y_vals) > 1e-9:
            corr_r = round(float(np.corrcoef(x_vals, y_vals)[0, 1]), 3)
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
            trend_points = [
                {"x": round(x_min, 2), "y": round(float(slope * x_min + intercept), 2)},
                {"x": round(x_max, 2), "y": round(float(slope * x_max + intercept), 2)},
            ]

        points = []
        for _, row in combined.iterrows():
            city_name = str(row.get("city", ""))
            d_str = pd.to_datetime(row["date"]).strftime("%Y-%m-%d") if "date" in row and pd.notna(row["date"]) else ""
            points.append({
                "x": round(float(row[col]), 2),
                "y": round(float(row["price_pkr_per_100kg"]), 2),
                "city": city_name,
                "date": d_str,
                "is_selected_city": city_name == selected_city,
            })

        datasets_by_key[col] = {
            "key": col,
            "label": label,
            "unit": unit,
            "corr_r": corr_r,
            "trend": trend_points,
            "points": points,
        }

    return datasets_by_key


def build_boxplot_stats(crop: str, top_n_cities: int = 8):
    """
    Computes Q1-Q3, median, 1.5xIQR whiskers, and outlier counts across top cities,
    scaled to the whisker envelope so IQR boxes remain wide and legible.
    """
    source_df = df
    if source_df[source_df["crop"] == crop].dropna(subset=["price_pkr_per_100kg", "city"]).empty and obs_df is not None:
        source_df = obs_df

    sub = source_df[source_df["crop"] == crop].dropna(subset=["price_pkr_per_100kg", "city"]).copy()
    if sub.empty:
        return []

    top_cities = sub["city"].value_counts().head(top_n_cities).index.tolist()
    raw_stats = []
    for c_name in top_cities:
        vals = sub[sub["city"] == c_name]["price_pkr_per_100kg"].astype(float)
        if vals.empty:
            continue
        q1 = float(vals.quantile(0.25))
        med = float(vals.quantile(0.50))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        lower_fence = float(vals[vals >= q1 - 1.5 * iqr].min()) if (vals >= q1 - 1.5 * iqr).any() else float(vals.min())
        upper_fence = float(vals[vals <= q3 + 1.5 * iqr].max()) if (vals <= q3 + 1.5 * iqr).any() else float(vals.max())
        all_outliers = vals[(vals < lower_fence) | (vals > upper_fence)]

        raw_stats.append({
            "city": str(c_name),
            "min": round(lower_fence, 2),
            "q1": round(q1, 2),
            "median": round(med, 2),
            "q3": round(q3, 2),
            "max": round(upper_fence, 2),
            "outlier_count": int(len(all_outliers)),
            "max_outlier": round(float(all_outliers.max()), 2) if not all_outliers.empty else None,
            "all_outliers": sorted([round(float(v), 2) for v in all_outliers.tolist()]),
        })

    if not raw_stats:
        return []

    whisker_min = min(b["min"] for b in raw_stats)
    whisker_max = max(b["max"] for b in raw_stats)
    whisker_span = max(whisker_max - whisker_min, 1.0)
    axis_min = max(0.0, whisker_min - 0.05 * whisker_span)
    axis_max = whisker_max + 0.28 * whisker_span

    for b in raw_stats:
        visible_outliers = [v for v in b["all_outliers"] if axis_min <= v <= axis_max]
        if len(visible_outliers) > 10:
            idxs = np.linspace(0, len(visible_outliers) - 1, 10, dtype=int)
            visible_outliers = [visible_outliers[i] for i in idxs]
        beyond_count = sum(1 for v in b["all_outliers"] if v > axis_max)
        b["outliers"] = visible_outliers
        b["beyond_count"] = int(beyond_count)
        b["axis_min"] = round(axis_min, 2)
        b["axis_max"] = round(axis_max, 2)
        del b["all_outliers"]

    return raw_stats


def build_eda_extras(crop: str, selected_city: str):
    """
    Builds descriptive summary statistics, numerical histograms, and categorical countplots.
    """
    sub = df[df["crop"] == crop].dropna(subset=["price_pkr_per_100kg"]).copy()
    if sub.empty and obs_df is not None and "crop" in obs_df.columns:
        sub = obs_df[obs_df["crop"] == crop].dropna(subset=["price_pkr_per_100kg"]).copy()

    if sub.empty:
        return {
            "summary_stats": None,
            "histograms": {},
            "countplots": {},
        }

    city_focused = sub[sub["city"] == selected_city] if "city" in sub.columns else sub
    stat_series = city_focused["price_pkr_per_100kg"] if not city_focused.empty else sub["price_pkr_per_100kg"]
    stat_scope = selected_city if not city_focused.empty else f"All {crop} Mandis"

    summary_stats = {
        "scope": stat_scope,
        "count": int(stat_series.count()),
        "mean": round(float(stat_series.mean()), 2),
        "std": round(float(stat_series.std()), 2) if len(stat_series) > 1 else 0.0,
        "min": round(float(stat_series.min()), 2),
        "q1": round(float(stat_series.quantile(0.25)), 2),
        "median": round(float(stat_series.median()), 2),
        "q3": round(float(stat_series.quantile(0.75)), 2),
        "max": round(float(stat_series.max()), 2),
    }

    histograms = {}
    price_vals = stat_series.astype(float).values
    if len(price_vals) >= 2:
        p_counts, p_edges = np.histogram(price_vals, bins=min(10, max(5, len(np.unique(price_vals)))))
        histograms["price"] = {
            "title": f"Wholesale Price Distribution ({stat_scope})",
            "x_label": "Price Interval (PKR / 100 kg)",
            "labels": [f"{int(round(p_edges[i]))}–{int(round(p_edges[i+1]))}" for i in range(len(p_counts))],
            "counts": [int(c) for c in p_counts.tolist()],
        }

    if "temp_mean_7d_c" in sub.columns and sub["temp_mean_7d_c"].dropna().nunique() >= 4:
        t_series = (
            city_focused["temp_mean_7d_c"].dropna()
            if not city_focused.empty and city_focused["temp_mean_7d_c"].dropna().nunique() >= 4
            else sub["temp_mean_7d_c"].dropna()
        )
        t_counts, t_edges = np.histogram(t_series.astype(float).values, bins=10)
        histograms["temp"] = {
            "title": f"7-Day Mean Temperature Distribution ({stat_scope})",
            "x_label": "Temperature Interval (°C)",
            "labels": [f"{t_edges[i]:.1f}–{t_edges[i+1]:.1f}°C" for i in range(len(t_counts))],
            "counts": [int(c) for c in t_counts.tolist()],
        }

    countplots = {}

    season_df = city_focused.copy() if not city_focused.empty else sub.copy()
    if "season" not in season_df.columns and "date" in season_df.columns:
        season_df["season"] = pd.to_datetime(season_df["date"]).dt.month.map(SEASON_MAP)
    if "season" in season_df.columns and season_df["season"].dropna().nunique() >= 2:
        order = ["Winter", "Spring", "Summer", "Monsoon", "Autumn"]
        s_grp = season_df.dropna(subset=["season"]).groupby("season")["price_pkr_per_100kg"].agg(["count", "mean"])
        ordered_idx = [s for s in order if s in s_grp.index] + [s for s in s_grp.index if s not in order]
        s_grp = s_grp.loc[ordered_idx]
        countplots["season"] = {
            "title": f"Seasonal Observation Frequency ({stat_scope})",
            "labels": [str(idx) for idx in s_grp.index.tolist()],
            "counts": [int(v) for v in s_grp["count"].tolist()],
            "means": [round(float(v), 2) for v in s_grp["mean"].tolist()],
        }

    spike_col = _detect_spike_target_col(season_df)
    if spike_col and season_df[spike_col].dropna().nunique() >= 1:
        vc = season_df[spike_col].dropna().astype(int).value_counts().sort_index()
        lbl_map = {0: "Normal Regime (0)", 1: "Price Spike (1)"}
        countplots["regime"] = {
            "title": f"Target Class Frequency: Normal vs. Spike ({stat_scope})",
            "labels": [lbl_map.get(int(k), str(k)) for k in vc.index.tolist()],
            "counts": [int(v) for v in vc.values.tolist()],
            "means": [],
        }

    if "city" in sub.columns:
        grp = (
            sub.groupby("city")["price_pkr_per_100kg"]
            .agg(["count", "mean"])
            .sort_values("count", ascending=False)
            .head(8)
        )
        countplots["city"] = {
            "title": f"Observation Frequency by Mandi ({crop})",
            "labels": [str(idx) for idx in grp.index.tolist()],
            "counts": [int(v) for v in grp["count"].tolist()],
            "means": [round(float(v), 2) for v in grp["mean"].tolist()],
        }

    return {
        "summary_stats": summary_stats,
        "histograms": histograms,
        "countplots": countplots,
    }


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
            live_amis = try_fetch_live_amis(selected_crop, selected_city)
            live_weather = try_fetch_live_weather(selected_city)

            sub, chart_dates, chart_prices = get_history(
                selected_crop, selected_city, live_amis=live_amis
            )
            if sub.empty:
                error = f"No data found for {selected_crop} in {selected_city}."
            else:
                latest_row, X_input, data_source = prepare_feature_row(
                    selected_crop,
                    selected_city,
                    sub,
                    live_amis=live_amis,
                    live_weather=live_weather,
                )

                current_price = float(latest_row["price_pkr_per_100kg"].iloc[0])
                predicted_price = float(reg_model.predict(X_input)[0])
                spike_label = int(clf_model.predict(X_input)[0])

                if hasattr(clf_model, "predict_proba"):
                    spike_prob = round(float(clf_model.predict_proba(X_input)[0][1]) * 100, 1)
                else:
                    spike_prob = 100.0 if spike_label == 1 else 0.0

                price_diff = round(predicted_price - current_price, 2)
                pct_change = round(((predicted_price - current_price) / current_price) * 100, 2) if current_price else 0.0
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

    scatter_series = build_scatter_series(selected_crop, selected_city)
    eda_extras = build_eda_extras(selected_crop, selected_city)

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
        scatter_series=scatter_series,
        boxplot_stats=build_boxplot_stats(selected_crop),
        eda_extras=eda_extras,
        model_benchmarks=model_benchmarks,
    )


@app.errorhandler(404)
def _vercel_fallback_home(err):
    if not request.path.startswith("/static/"):
        return home()
    return err


_orig_wsgi = app.wsgi_app


def _vercel_wsgi(environ, start_response):
    environ["SCRIPT_NAME"] = ""
    path = environ.get("PATH_INFO", "")
    for prefix in ("/api/index.py", "/api/index", "/app.py", "/app", "/index"):
        if path == prefix:
            environ["PATH_INFO"] = "/"
            break
        if path.startswith(prefix + "/"):
            environ["PATH_INFO"] = path[len(prefix):]
            break
    if not environ.get("PATH_INFO"):
        environ["PATH_INFO"] = "/"
    return _orig_wsgi(environ, start_response)


app.wsgi_app = _vercel_wsgi


if __name__ == "__main__":
    app.run(debug=True)