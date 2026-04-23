import argparse
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

# --- Configuration & Constants ---

CAT_COLS = ["join_chl_type", "is_permonth_fee"]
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
    tune_params: bool = True
    n_trials: int = 20

# --- Helper Functions ---

def _safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def _read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, engine="pyarrow")
    except Exception:
        return pd.read_csv(path)

def _coerce_dates(df: pd.DataFrame) -> pd.DataFrame:
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

# --- Feature Engineering ---

def _make_date_features(df: pd.DataFrame, reference_date: datetime = None) -> pd.DataFrame:
    new_feats = {}
    for c in DATE_COLS:
        if c not in df.columns:
            continue
        # Existing features
        new_feats[f"{c}__isnull"] = df[c].isna().astype(np.int8)
        new_feats[f"{c}__month"] = df[c].dt.month.fillna(0).astype(np.int16)
        new_feats[f"{c}__dow"] = df[c].dt.dayofweek.fillna(-1).astype(np.int16)
        
        # Recency: days since reference date
        if reference_date:
            new_feats[f"{c}__recency"] = (reference_date - df[c]).dt.days.fillna(-999).astype(np.int32)

    # Diffs
    def _diff_days(a: str, b: str) -> None:
        if a in df.columns and b in df.columns:
            dd = (df[a] - df[b]).dt.days
            new_feats[f"{a}__minus__{b}__days"] = dd.fillna(-9999).astype(np.int32)

    _diff_days("last_comm_date", "last_call_date")
    _diff_days("last_comm_date", "last_onnet_date")
    _diff_days("last_comm_date", "last_sms_date")
    _diff_days("last_call_date", "last_sms_date")
    _diff_days("last_onnet_date", "last_call_date")
    _diff_days("join_date", "main_offer_eff_date")

    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    df = df.drop(columns=[c for c in DATE_COLS if c in df.columns])
    return df

def _make_fee_stats_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    # Fee columns: total_fee (curr), total_fee_1, ..., total_fee_6
    for base in ["total_fee", "total_tax_fee"]:
        cols = [base] + [f"{base}_{i}" for i in range(1, 7)]
        cols = [c for c in cols if c in df.columns]
        if len(cols) > 1:
            mean_val = df[cols].mean(axis=1).astype(np.float32)
            std_val = df[cols].std(axis=1).astype(np.float32)
            new_feats[f"{base}__mean"] = mean_val
            new_feats[f"{base}__std"] = std_val
            new_feats[f"{base}__max"] = df[cols].max(axis=1).astype(np.float32)
            new_feats[f"{base}__min"] = df[cols].min(axis=1).astype(np.float32)
            
            # Simple trend: (curr - mean) / (std + 1e-9)
            new_feats[f"{base}__trend_score"] = ((df[base] - mean_val) / (std_val + 1e-9)).astype(np.float32)
            
            # Slope: simple linear fit slope approximation (last - first) / period
            new_feats[f"{base}__slope"] = (df[base] - df[cols[-1]]) / (len(cols) - 1)
            
    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return df

def _make_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    # Fee deltas
    fee_cols = ["total_fee", "total_tax_fee"]
    for base in fee_cols:
        if base in df.columns and f"{base}_1" in df.columns:
            new_feats[f"{base}__delta_0_1"] = (df[base] - df[f"{base}_1"]).astype(np.float32)
        if f"{base}_1" in df.columns and f"{base}_2" in df.columns:
            new_feats[f"{base}__delta_1_2"] = (df[f"{base}_1"] - df[f"{base}_2"]).astype(np.float32)

    # Terminal GPRS deltas
    for prefix in ["last_term", "most_term"]:
        a = f"{prefix}_gprs"
        b = f"{prefix}_l_gprs"
        if a in df.columns and b in df.columns:
            new_feats[f"{prefix}__gprs_delta"] = (df[a] - df[b]).astype(np.float32)
    
    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return df

def _make_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    na_cnt = df.isna().sum(axis=1)
    df["__na_count"] = na_cnt.astype(np.int16)
    df["__na_ratio"] = (na_cnt / max(1, df.shape[1])).astype(np.float32)
    return df

def _add_log1p_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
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
        if (s.dropna() < 0).any():
            continue
        new_feats[f"{c}__log1p"] = np.log1p(s).astype(np.float32)
    
    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return df

def _prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Categorical harmonization
    for c in CAT_COLS:
        if c in train_df.columns:
            all_vals = pd.concat([train_df[c], test_df[c]], axis=0).astype("string")
            cats = pd.Index(all_vals.dropna().unique())
            train_df[c] = pd.Categorical(train_df[c].astype("string"), categories=cats)
            test_df[c] = pd.Categorical(test_df[c].astype("string"), categories=cats)

    train_df = _coerce_dates(train_df)
    test_df = _coerce_dates(test_df)
    
    # Reference date for recency
    all_dates = pd.concat([train_df[c] for c in DATE_COLS if c in train_df.columns] + 
                          [test_df[c] for c in DATE_COLS if c in test_df.columns])
    ref_date = all_dates.max()
    print(f"Reference date for recency: {ref_date}")

    for df in (train_df, test_df):
        # We need to assign back because these functions might return new DataFrames or modify in place
        # but let's be safe and use a consistent pattern.
        pass # placeholder for loop logic if needed
        
    train_df = _make_date_features(train_df, ref_date)
    test_df = _make_date_features(test_df, ref_date)
    
    train_df = _make_fee_stats_features(train_df)
    test_df = _make_fee_stats_features(test_df)
    
    train_df = _make_delta_features(train_df)
    test_df = _make_delta_features(test_df)
    
    train_df = _make_missingness_features(train_df)
    test_df = _make_missingness_features(test_df)

    return train_df, test_df

def _drop_constant_columns(train_X: pd.DataFrame, test_X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    nunique = train_X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        train_X = train_X.drop(columns=const_cols)
        test_X = test_X.drop(columns=const_cols, errors="ignore")
    return train_X, test_X, const_cols

# --- Model Training & Tuning ---

def _get_lgbm_params(trial: optuna.Trial, pos_weight: float) -> dict:
    return {
        "n_estimators": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 255),
        "max_depth": trial.suggest_int("max_depth", 5, 15),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "scale_pos_weight": pos_weight,
        "objective": "binary",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }

def _tune_params(X: pd.DataFrame, y: np.ndarray, pos_weight: float, n_trials: int) -> dict:
    def objective(trial):
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = []
        params = _get_lgbm_params(trial, pos_weight)
        
        # Use a smaller subset for faster tuning if data is huge, 
        # but here we'll use full data with 3-fold CV for better params.
        for tr_idx, va_idx in skf.split(X, y):
            X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
            X_va, y_va = X.iloc[va_idx], y[va_idx]
            
            model = LGBMClassifier(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[])
            
            preds = model.predict(X_va)
            score = f1_score(y_va, preds, average="weighted")
            scores.append(score)
            
        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params

def _fit_lgbm(train_X: pd.DataFrame, train_y: np.ndarray, valid_X: pd.DataFrame, valid_y: np.ndarray, params: dict) -> LGBMClassifier:
    model = LGBMClassifier(**params)
    model.fit(
        train_X,
        train_y,
        eval_set=[(valid_X, valid_y)],
        eval_metric="binary_logloss",
        callbacks=[],
    )
    return model

def _best_threshold_weighted_f1(y_true: np.ndarray, proba: np.ndarray, step: float) -> tuple[float, float]:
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

def _ensure_submission_format(sub_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    assert list(sub_df.columns) == ["user_id", "churn_target"]
    assert sub_df.shape[0] == test_df.shape[0]
    assert sub_df["user_id"].isna().sum() == 0
    assert sub_df["user_id"].nunique() == test_df.shape[0]
    assert (sub_df["user_id"].values == test_df["user_id"].values).all()
    assert sub_df["churn_target"].isin([0, 1]).all()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--submit_sample_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cv_folds", type=int, default=5)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--n_trials", type=int, default=20)
    ap.add_argument("--no_tune", action="store_true")
    args = ap.parse_args()

    cfg = RunConfig(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        submit_sample_csv=args.submit_sample_csv,
        out_dir=args.out_dir,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
        n_trials=args.n_trials,
        tune_params=(not args.no_tune),
    )

    _safe_makedirs(cfg.out_dir)

    print("Loading data...")
    train_df = _read_csv(cfg.train_csv)
    test_df = _read_csv(cfg.test_csv)
    submit_sample = _read_csv(cfg.submit_sample_csv)

    y = train_df["churn_target"].astype(np.int8).values
    pos_weight = (len(y) - np.sum(y)) / np.sum(y)
    print(f"Class imbalance ratio (pos_weight): {pos_weight:.4f}")

    train_df = train_df.drop(columns=["churn_target"])

    print("Feature engineering...")
    train_df, test_df = _prepare_features(train_df, test_df)
    if cfg.use_log1p_features:
        train_df = _add_log1p_features(train_df)
        test_df = _add_log1p_features(test_df)

    train_ids = train_df["user_id"].astype(str).values
    test_ids = test_df["user_id"].astype(str).values
    train_X = train_df.drop(columns=["user_id"])
    test_X = test_df.drop(columns=["user_id"])

    train_X, test_X, const_cols = _drop_constant_columns(train_X, test_X)

    for c in CAT_COLS:
        if c in train_X.columns:
            train_X[c] = train_X[c].astype("category")
            test_X[c] = test_X[c].astype("category")

    best_params = {
        "n_estimators": 4000,
        "learning_rate": 0.03,
        "num_leaves": 64,
        "max_depth": -1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 3.0,
        "min_child_samples": 30,
        "scale_pos_weight": pos_weight,
        "objective": "binary",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }

    if cfg.tune_params:
        print(f"Tuning parameters with Optuna ({cfg.n_trials} trials)...")
        # Tuning on a sample if data is too large for time constraints, 
        # but let's try full data first if memory allows.
        tuned_params = _tune_params(train_X, y, pos_weight, cfg.n_trials)
        best_params.update(tuned_params)
        print(f"Best tuned params: {tuned_params}")

    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    oof_proba = np.zeros(train_X.shape[0], dtype=np.float32)
    test_proba_folds = []
    fold_thresholds = []
    fold_scores = []

    print(f"Starting {cfg.cv_folds}-fold cross validation...")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_X, y), start=1):
        X_tr, y_tr = train_X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = train_X.iloc[va_idx], y[va_idx]

        model = _fit_lgbm(X_tr, y_tr, X_va, y_va, best_params)
        proba_va = model.predict_proba(X_va)[:, 1].astype(np.float32)
        oof_proba[va_idx] = proba_va

        t_best, f1_best = _best_threshold_weighted_f1(y_va, proba_va, step=cfg.threshold_step)
        fold_thresholds.append(t_best)
        fold_scores.append(f1_best)
        print(f"Fold {fold} Weighted F1: {f1_best:.6f} at threshold {t_best:.4f}")

        proba_test = model.predict_proba(test_X)[:, 1].astype(np.float32)
        test_proba_folds.append(proba_test)

        if cfg.save_models:
            joblib.dump(model, os.path.join(cfg.out_dir, f"lgbm_opt_fold{fold}.joblib"))

    test_proba = np.mean(np.vstack(test_proba_folds), axis=0)
    global_threshold = float(np.median(fold_thresholds))

    oof_pred = (oof_proba >= global_threshold).astype(np.int8)
    oof_f1_weighted = float(f1_score(y, oof_pred, average="weighted"))

    submit = submit_sample.copy()
    submit["user_id"] = test_ids
    submit["churn_target"] = (test_proba >= global_threshold).astype(np.int8)
    submit = submit[["user_id", "churn_target"]]
    _ensure_submission_format(submit, test_df.assign(user_id=test_ids))

    submit.to_csv(os.path.join(cfg.out_dir, "submission_v2.csv"), index=False, encoding="utf-8")

    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "best_params": best_params,
        "const_cols_dropped": const_cols,
        "fold_thresholds": fold_thresholds,
        "fold_scores_weighted_f1": fold_scores,
        "global_threshold_median": global_threshold,
        "oof_weighted_f1_at_global_threshold": oof_f1_weighted,
    }
    with open(os.path.join(cfg.out_dir, "run_meta_v2.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\nOptimization Complete!")
    print(f"OOF Weighted F1: {oof_f1_weighted:.6f}")
    print(f"Results saved to {cfg.out_dir}/submission_v2.csv")

if __name__ == "__main__":
    main()
