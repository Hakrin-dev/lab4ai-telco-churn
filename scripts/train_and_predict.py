import argparse
import csv
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


BASE_CAT_COLS = ["join_chl_type", "is_permonth_fee"]
DATE_COLS = [
    "main_offer_eff_date",
    "join_date",
    "last_term_fisrt_date",
    "last_term_last_date",
    "most_term_fisrt_date",
    "most_term_last_date",
    "last_comm_date",
    "last_onnet_date",
    "last_call_date",
    "last_sms_date",
]


@dataclass
class RunConfig:
    train_csv: str
    test_csv: str
    submit_sample_csv: str
    out_dir: str
    cv_folds: int = 5
    random_state: int = 42
    threshold_step: float = 0.001
    use_log1p_features: bool = True
    save_models: bool = True
    use_catboost: bool = False
    blend_lgb_weight: float = 0.5
    exp_id: str = "exp_000"
    exp_log_csv: str = "experiment_log.csv"


def _safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_csv(path: str) -> pd.DataFrame:
    # Use pyarrow engine when available (faster & more memory-friendly).
    try:
        return pd.read_csv(path, engine="pyarrow")
    except Exception:
        return pd.read_csv(path)


def _coerce_dates(df: pd.DataFrame) -> pd.DataFrame:
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _make_date_features(df: pd.DataFrame) -> pd.DataFrame:
    # Missingness is a strong signal in telecom behavior fields.
    for c in DATE_COLS:
        if c not in df.columns:
            continue
        df[f"{c}__isnull"] = df[c].isna().astype(np.int8)
        df[f"{c}__month"] = df[c].dt.month.fillna(0).astype(np.int16)
        df[f"{c}__dow"] = df[c].dt.dayofweek.fillna(-1).astype(np.int16)

    # A few safe date diffs (only uses given date columns; no "observation_date" required).
    def _diff_days(a: str, b: str) -> None:
        if a in df.columns and b in df.columns:
            dd = (df[a] - df[b]).dt.days
            df[f"{a}__minus__{b}__days"] = dd.fillna(-9999).astype(np.int32)

    _diff_days("last_comm_date", "last_call_date")
    _diff_days("last_comm_date", "last_onnet_date")
    _diff_days("last_comm_date", "last_sms_date")
    _diff_days("last_call_date", "last_sms_date")
    _diff_days("last_onnet_date", "last_call_date")
    _diff_days("join_date", "main_offer_eff_date")

    # Drop raw datetime columns (LightGBM sklearn wrapper does not accept datetime dtype).
    df = df.drop(columns=[c for c in DATE_COLS if c in df.columns])
    return df


def _make_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    # Global missingness count / ratio.
    na_cnt = df.isna().sum(axis=1)
    df["__na_count"] = na_cnt.astype(np.int16)
    df["__na_ratio"] = (na_cnt / max(1, df.shape[1])).astype(np.float32)
    return df


def _make_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-6
    pairs = [
        ("out_plan_call_fee", "call_fee", "ratio_outplan_call"),
        ("out_plan_onnet_fee", "gprs_fee", "ratio_outplan_net"),
        ("call_num", "call_days", "ratio_callnum_day"),
        ("onnet_num", "onnet_days", "ratio_onnetnum_day"),
        ("sum_down_flow", "sum_up_flow", "ratio_down_up_flow"),
    ]
    for a, b, name in pairs:
        if a in df.columns and b in df.columns:
            df[name] = (df[a] / (df[b] + eps)).astype(np.float32)
    return df


def _make_module_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    module_patterns = {
        "term": ["last_term_", "most_term_"],
        "sms": ["sms", "p2p_sms", "last_sms_date", "fact_sms"],
        "flow": ["flow", "gprs", "onnet", "sum_up_flow", "sum_down_flow"],
        "fee": ["fee", "arpu"],
    }
    total_cols = max(1, df.shape[1])
    for name, pats in module_patterns.items():
        cols = [c for c in df.columns if any(p in c for p in pats)]
        if not cols:
            continue
        miss_cnt = df[cols].isna().sum(axis=1)
        df[f"__miss_{name}_count"] = miss_cnt.astype(np.int16)
        df[f"__miss_{name}_ratio"] = (miss_cnt / max(1, len(cols))).astype(np.float32)
    df["__miss_global_ratio"] = (df.isna().sum(axis=1) / total_cols).astype(np.float32)
    return df


def _make_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    # Fee deltas (month t vs t-1)
    fee_cols = ["total_fee", "total_tax_fee"]
    for base in fee_cols:
        if base in df.columns and f"{base}_1" in df.columns:
            df[f"{base}__delta_0_1"] = (df[base] - df[f"{base}_1"]).astype(np.float32)
        if f"{base}_1" in df.columns and f"{base}_2" in df.columns:
            df[f"{base}__delta_1_2"] = (df[f"{base}_1"] - df[f"{base}_2"]).astype(np.float32)

    # Terminal GPRS deltas
    for prefix in ["last_term", "most_term"]:
        a = f"{prefix}_gprs"
        b = f"{prefix}_l_gprs"
        if a in df.columns and b in df.columns:
            df[f"{prefix}__gprs_delta"] = (df[a] - df[b]).astype(np.float32)
    return df


def _add_log1p_features(df: pd.DataFrame) -> pd.DataFrame:
    # Long-tail columns often benefit from log1p(x); add as extra features.
    # Only apply to non-negative numeric columns to avoid domain issues.
    candidates = []
    for c in df.columns:
        if c in ["churn_target", "user_id"]:
            continue
        if any(k in c for k in ["flow", "gprs", "dur", "num", "fee"]):
            candidates.append(c)

    for c in candidates:
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        s = df[c]
        # Skip if it contains negative values (rare but exists in oth_fee).
        if (s.dropna() < 0).any():
            continue
        df[f"{c}__log1p"] = np.log1p(s).astype(np.float32)
    return df


def _infer_extra_category_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in ["user_id", "churn_target"]:
            continue
        if c.startswith("is_") or c.startswith("if_"):
            cols.append(c)
            continue
        if c in ["gender", "grade", "billing_type", "area_id", "user_type", "brand_id"]:
            cols.append(c)
    return sorted(set(cols))


def _prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    cat_cols = sorted(set(BASE_CAT_COLS + _infer_extra_category_columns(train_df)))
    # Harmonize categoricals by concatenating categories from train+test.
    for c in cat_cols:
        if c in train_df.columns:
            all_vals = pd.concat([train_df[c], test_df[c]], axis=0).astype("string")
            cats = pd.Index(all_vals.dropna().unique())
            train_df[c] = pd.Categorical(train_df[c].astype("string"), categories=cats)
            test_df[c] = pd.Categorical(test_df[c].astype("string"), categories=cats)

    train_df = _coerce_dates(train_df)
    test_df = _coerce_dates(test_df)

    train_df = _make_date_features(train_df)
    test_df = _make_date_features(test_df)
    train_df = _make_delta_features(train_df)
    test_df = _make_delta_features(test_df)
    train_df = _make_ratio_features(train_df)
    test_df = _make_ratio_features(test_df)
    train_df = _make_missingness_features(train_df)
    test_df = _make_missingness_features(test_df)
    train_df = _make_module_missing_features(train_df)
    test_df = _make_module_missing_features(test_df)

    return train_df, test_df, cat_cols


def _drop_constant_columns(train_X: pd.DataFrame, test_X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    nunique = train_X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        train_X = train_X.drop(columns=const_cols)
        test_X = test_X.drop(columns=const_cols, errors="ignore")
    return train_X, test_X, const_cols


def _fit_lgbm(train_X: pd.DataFrame, train_y: np.ndarray, valid_X: pd.DataFrame, valid_y: np.ndarray) -> LGBMClassifier:
    model = LGBMClassifier(
        n_estimators=4000,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=3.0,
        min_child_samples=30,
        objective="binary",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_X,
        train_y,
        eval_set=[(valid_X, valid_y)],
        eval_metric="binary_logloss",
        callbacks=[],
    )
    return model


def _fit_catboost(
    train_X: pd.DataFrame,
    train_y: np.ndarray,
    valid_X: pd.DataFrame,
    valid_y: np.ndarray,
    cat_cols: list[str],
) -> "CatBoostClassifier":
    if CatBoostClassifier is None:
        raise ImportError("catboost is not installed. Set --use_catboost only after installing catboost.")

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=5.0,
        random_strength=1.0,
        n_estimators=2500,
        verbose=False,
        random_seed=42,
    )

    # CatBoost requires categorical features to be int/string without NaN.
    # Convert category-like columns to string and replace missing values.
    train_cb = train_X.copy()
    valid_cb = valid_X.copy()
    for c in cat_cols:
        if c in train_cb.columns:
            train_cb[c] = train_cb[c].astype("string").fillna("__MISSING__").astype(str)
            valid_cb[c] = valid_cb[c].astype("string").fillna("__MISSING__").astype(str)

    cat_idx = [train_cb.columns.get_loc(c) for c in cat_cols if c in train_cb.columns]
    model.fit(
        train_cb,
        train_y,
        eval_set=(valid_cb, valid_y),
        cat_features=cat_idx,
        use_best_model=False,
    )
    return model


def _prepare_catboost_infer_frame(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cat_cols:
        if c in out.columns:
            out[c] = out[c].astype("string").fillna("__MISSING__").astype(str)
    return out


def _best_threshold_weighted_f1(y_true: np.ndarray, proba: np.ndarray, step: float) -> tuple[float, float]:
    # Scan thresholds in [0, 1] inclusive.
    thresholds = np.arange(0.0, 1.0 + 1e-12, step, dtype=np.float32)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        pred = (proba >= t).astype(np.int8)
        s = f1_score(y_true, pred, average="weighted")
        if s > best_f1:
            best_f1 = s
            best_t = float(t)
    return best_t, float(best_f1)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _ensure_submission_format(sub_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    assert list(sub_df.columns) == ["user_id", "churn_target"]
    assert sub_df.shape[0] == test_df.shape[0]
    assert sub_df["user_id"].isna().sum() == 0
    assert sub_df["user_id"].nunique() == test_df["user_id"].nunique() == test_df.shape[0]
    assert (sub_df["user_id"].values == test_df["user_id"].values).all(), "user_id order mismatch vs test.csv"
    assert sub_df["churn_target"].isin([0, 1]).all()


def _append_experiment_log(csv_path: str, row: dict) -> None:
    header = [
        "exp_id",
        "datetime",
        "code_version",
        "feature_version",
        "model_family",
        "cv_scheme",
        "seed",
        "folds",
        "train_rows",
        "feature_count",
        "params_json",
        "threshold_method",
        "best_threshold",
        "oof_f1_weighted",
        "oof_f1_macro",
        "oof_precision",
        "oof_recall",
        "fold_std",
        "blend_weights",
        "submission_file",
        "public_score",
        "private_score",
        "status",
        "notes",
    ]
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--submit_sample_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cv_folds", type=int, default=5)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--threshold_step", type=float, default=0.001)
    ap.add_argument("--no_log1p", action="store_true", help="Disable log1p feature generation")
    ap.add_argument("--use_catboost", action="store_true")
    ap.add_argument("--blend_lgb_weight", type=float, default=0.5)
    ap.add_argument("--exp_id", type=str, default="exp_000")
    ap.add_argument("--feature_version", type=str, default="fv_base_plus")
    ap.add_argument("--exp_log_csv", type=str, default="experiment_log.csv")
    ap.add_argument("--notes", type=str, default="")
    args = ap.parse_args()

    cfg = RunConfig(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        submit_sample_csv=args.submit_sample_csv,
        out_dir=args.out_dir,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
        threshold_step=args.threshold_step,
        use_log1p_features=(not args.no_log1p),
        use_catboost=args.use_catboost,
        blend_lgb_weight=args.blend_lgb_weight,
        exp_id=args.exp_id,
        exp_log_csv=args.exp_log_csv,
    )

    _safe_makedirs(cfg.out_dir)

    train_df = _read_csv(cfg.train_csv)
    test_df = _read_csv(cfg.test_csv)
    submit_sample = _read_csv(cfg.submit_sample_csv)

    y = train_df["churn_target"].astype(np.int8).values
    train_df = train_df.drop(columns=["churn_target"])

    # Feature engineering
    train_df, test_df, cat_cols = _prepare_features(train_df, test_df)
    if cfg.use_log1p_features:
        train_df = _add_log1p_features(train_df)
        test_df = _add_log1p_features(test_df)

    # Separate id
    train_ids = train_df["user_id"].astype(str).values
    test_ids = test_df["user_id"].astype(str).values
    train_X = train_df.drop(columns=["user_id"])
    test_X = test_df.drop(columns=["user_id"])

    # Drop constant columns (detected on train; apply to both)
    train_X, test_X, const_cols = _drop_constant_columns(train_X, test_X)

    # LightGBM expects numeric/categorical types; ensure category dtypes remain for CAT_COLS.
    for c in cat_cols:
        if c in train_X.columns:
            train_X[c] = train_X[c].astype("category")
            test_X[c] = test_X[c].astype("category")

    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    oof_proba = np.zeros(train_X.shape[0], dtype=np.float32)
    test_proba_lgb_folds = []
    test_proba_cat_folds = []
    oof_proba_lgb = np.zeros(train_X.shape[0], dtype=np.float32)
    oof_proba_cat = np.zeros(train_X.shape[0], dtype=np.float32)
    fold_thresholds = []
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_X, y), start=1):
        X_tr, y_tr = train_X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = train_X.iloc[va_idx], y[va_idx]

        model = _fit_lgbm(X_tr, y_tr, X_va, y_va)
        proba_va = model.predict_proba(X_va)[:, 1].astype(np.float32)
        oof_proba[va_idx] = proba_va
        oof_proba_lgb[va_idx] = proba_va

        t_best, f1_best = _best_threshold_weighted_f1(y_va, proba_va, step=cfg.threshold_step)
        fold_thresholds.append(t_best)
        fold_scores.append(f1_best)

        proba_test = model.predict_proba(test_X)[:, 1].astype(np.float32)
        test_proba_lgb_folds.append(proba_test)

        if cfg.save_models:
            joblib.dump(model, os.path.join(cfg.out_dir, f"lgbm_fold{fold}.joblib"))

        if cfg.use_catboost:
            cat_model = _fit_catboost(X_tr, y_tr, X_va, y_va, cat_cols=cat_cols)
            X_va_cb = _prepare_catboost_infer_frame(X_va, cat_cols=cat_cols)
            X_te_cb = _prepare_catboost_infer_frame(test_X, cat_cols=cat_cols)
            cat_va = cat_model.predict_proba(X_va_cb)[:, 1].astype(np.float32)
            cat_te = cat_model.predict_proba(X_te_cb)[:, 1].astype(np.float32)
            oof_proba_cat[va_idx] = cat_va
            test_proba_cat_folds.append(cat_te)
            if cfg.save_models:
                cat_model.save_model(os.path.join(cfg.out_dir, f"catboost_fold{fold}.cbm"))
    test_proba_lgb = np.mean(np.vstack(test_proba_lgb_folds), axis=0)
    global_threshold_fold_median = float(np.median(fold_thresholds))
    # Stronger choice: search threshold directly on OOF.
    global_threshold_oof, global_f1_oof = _best_threshold_weighted_f1(y, oof_proba_lgb, step=cfg.threshold_step)
    selected_threshold = global_threshold_oof

    model_family = "lgbm"
    blend_weights = ""
    if cfg.use_catboost and len(test_proba_cat_folds) == cfg.cv_folds:
        test_proba_cat = np.mean(np.vstack(test_proba_cat_folds), axis=0)
        oof_blend = (cfg.blend_lgb_weight * oof_proba_lgb) + ((1.0 - cfg.blend_lgb_weight) * oof_proba_cat)
        test_proba = (cfg.blend_lgb_weight * test_proba_lgb) + ((1.0 - cfg.blend_lgb_weight) * test_proba_cat)
        selected_threshold, global_f1_oof = _best_threshold_weighted_f1(y, oof_blend, step=cfg.threshold_step)
        oof_proba = oof_blend
        model_family = "blend"
        blend_weights = json.dumps({"lgbm": cfg.blend_lgb_weight, "catboost": 1.0 - cfg.blend_lgb_weight})
    else:
        test_proba = test_proba_lgb

    oof_pred = (oof_proba >= selected_threshold).astype(np.int8)
    metrics = _compute_metrics(y, oof_pred)

    # Build submission
    submit = submit_sample.copy()
    submit["user_id"] = test_ids
    submit["churn_target"] = (test_proba >= selected_threshold).astype(np.int8)
    submit = submit[["user_id", "churn_target"]]
    _ensure_submission_format(submit, test_df.assign(user_id=test_ids))

    # Persist artifacts
    pd.DataFrame({"user_id": train_ids, "oof_proba": oof_proba}).to_csv(
        os.path.join(cfg.out_dir, "oof_proba.csv"), index=False, encoding="utf-8"
    )
    pd.DataFrame({"user_id": test_ids, "test_proba": test_proba}).to_csv(
        os.path.join(cfg.out_dir, "test_proba.csv"), index=False, encoding="utf-8"
    )
    submit.to_csv(os.path.join(cfg.out_dir, "submission.csv"), index=False, encoding="utf-8")

    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "const_cols_dropped": const_cols,
        "cat_cols_used": [c for c in cat_cols if c in train_X.columns],
        "fold_thresholds": fold_thresholds,
        "fold_scores_weighted_f1": fold_scores,
        "global_threshold_fold_median": global_threshold_fold_median,
        "global_threshold_oof_best": selected_threshold,
        "global_f1_oof_search": global_f1_oof,
        "oof_metrics_at_selected_threshold": metrics,
        "threshold_method": "oof_global_search",
        "model_family": model_family,
        "blend_weights": blend_weights,
    }
    with open(os.path.join(cfg.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Append experiment ledger in the requested normalized format.
    _append_experiment_log(
        cfg.exp_log_csv,
        {
            "exp_id": cfg.exp_id,
            "datetime": datetime.utcnow().isoformat() + "Z",
            "code_version": "manual",
            "feature_version": args.feature_version,
            "model_family": model_family,
            "cv_scheme": "StratifiedKFold",
            "seed": cfg.random_state,
            "folds": cfg.cv_folds,
            "train_rows": train_X.shape[0],
            "feature_count": train_X.shape[1],
            "params_json": json.dumps(
                {
                    "lgbm": {
                        "n_estimators": 4000,
                        "learning_rate": 0.03,
                        "num_leaves": 64,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                        "reg_alpha": 1.0,
                        "reg_lambda": 3.0,
                        "min_child_samples": 30,
                    },
                    "use_catboost": cfg.use_catboost,
                },
                ensure_ascii=False,
            ),
            "threshold_method": "oof_global_search",
            "best_threshold": selected_threshold,
            "oof_f1_weighted": metrics["weighted_f1"],
            "oof_f1_macro": metrics["macro_f1"],
            "oof_precision": metrics["precision_weighted"],
            "oof_recall": metrics["recall_weighted"],
            "fold_std": float(np.std(fold_scores)),
            "blend_weights": blend_weights,
            "submission_file": os.path.join(cfg.out_dir, "submission.csv"),
            "public_score": "",
            "private_score": "",
            "status": "ran",
            "notes": args.notes,
        },
    )

    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

