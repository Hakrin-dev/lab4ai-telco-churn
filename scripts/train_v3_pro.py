import argparse
import json
import os
import gc
from dataclasses import dataclass, asdict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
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
    cv_folds: int = 3
    random_state: int = 42
    threshold_step: float = 0.001
    use_log1p_features: bool = True
    save_models: bool = True
    lgbm_weight: float = 0.5
    cat_weight: float = 0.5

# --- Helper Functions ---

def _safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def _read_csv(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, engine="pyarrow")
    except Exception:
        df = pd.read_csv(path)
    
    # Downcast numeric columns to save memory
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = pd.to_numeric(df[col], downcast='float')
    for col in df.select_dtypes(include=['int64']).columns:
        df[col] = pd.to_numeric(df[col], downcast='integer')
        
    return df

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
        new_feats[f"{c}__isnull"] = df[c].isna().astype(np.int8)
        new_feats[f"{c}__month"] = df[c].dt.month.fillna(0).astype(np.int8)
        new_feats[f"{c}__dow"] = df[c].dt.dayofweek.fillna(-1).astype(np.int8)
        if reference_date:
            new_feats[f"{c}__recency"] = (reference_date - df[c]).dt.days.fillna(-999).astype(np.int32)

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

def _make_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    # Usage Efficiency
    ratios = [
        ("fact_flow", "flow", "usage_efficiency_flow"),
        ("fact_call", "call", "usage_efficiency_call"),
        ("fact_sms", "sms", "usage_efficiency_sms"),
    ]
    for num, den, name in ratios:
        if num in df.columns and den in df.columns:
            new_feats[name] = (df[num] / (df[den] + 1e-9)).astype(np.float32)
    
    # Fee Ratio
    if "total_fee" in df.columns and "main_offer_price" in df.columns:
        new_feats["fee_over_price_ratio"] = (df["total_fee"] / (df["main_offer_price"] + 1e-9)).astype(np.float32)
        
    # Active ratio
    if "comm_days" in df.columns:
        new_feats["active_days_ratio"] = (df["comm_days"] / 30.0).astype(np.float32)
        
    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return df

def _make_fee_stats_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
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
            new_feats[f"{base}__trend_score"] = ((df[base] - mean_val) / (std_val + 1e-9)).astype(np.float32)
            new_feats[f"{base}__slope"] = (df[base] - df[cols[-1]]) / (len(cols) - 1)
            
    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return df

def _make_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    fee_cols = ["total_fee", "total_tax_fee"]
    for base in fee_cols:
        if base in df.columns and f"{base}_1" in df.columns:
            new_feats[f"{base}__delta_0_1"] = (df[base] - df[f"{base}_1"]).astype(np.float32)
        if f"{base}_1" in df.columns and f"{base}_2" in df.columns:
            new_feats[f"{base}__delta_1_2"] = (df[f"{base}_1"] - df[f"{base}_2"]).astype(np.float32)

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
    for c in CAT_COLS:
        if c in train_df.columns:
            all_vals = pd.concat([train_df[c], test_df[c]], axis=0).astype("string")
            cats = pd.Index(all_vals.dropna().unique())
            train_df[c] = pd.Categorical(train_df[c].astype("string"), categories=cats)
            test_df[c] = pd.Categorical(test_df[c].astype("string"), categories=cats)

    train_df = _coerce_dates(train_df)
    test_df = _coerce_dates(test_df)
    
    all_dates = pd.concat([train_df[c] for c in DATE_COLS if c in train_df.columns] + 
                          [test_df[c] for c in DATE_COLS if c in test_df.columns])
    ref_date = all_dates.max()
    print(f"Reference date for recency: {ref_date}")

    train_df = _make_date_features(train_df, ref_date)
    test_df = _make_date_features(test_df, ref_date)
    
    train_df = _make_ratio_features(train_df)
    test_df = _make_ratio_features(test_df)
    
    train_df = _make_fee_stats_features(train_df)
    test_df = _make_fee_stats_features(test_df)
    
    train_df = _make_delta_features(train_df)
    test_df = _make_delta_features(test_df)
    
    train_df = _make_missingness_features(train_df)
    test_df = _make_missingness_features(test_df)

    return train_df, test_df

def _target_encoding_oof(train_X, y, test_X, col):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded = np.zeros(train_X.shape[0], dtype=np.float32)
    test_encoded = np.zeros(test_X.shape[0], dtype=np.float32)
    global_mean = y.mean()
    
    for tr_idx, va_idx in skf.split(train_X, y):
        tr_df = pd.DataFrame({col: train_X.iloc[tr_idx][col], 'y': y[tr_idx]})
        mapping = tr_df.groupby(col)['y'].mean()
        train_encoded[va_idx] = train_X.iloc[va_idx][col].map(mapping).fillna(global_mean).values
        
    full_tr_df = pd.DataFrame({col: train_X[col], 'y': y})
    full_mapping = full_tr_df.groupby(col)['y'].mean()
    test_encoded = test_X[col].map(full_mapping).fillna(global_mean).values
    
    return train_encoded, test_encoded

def _drop_constant_columns(train_X: pd.DataFrame, test_X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    nunique = train_X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        train_X = train_X.drop(columns=const_cols)
        test_X = test_X.drop(columns=const_cols, errors="ignore")
    return train_X, test_X, const_cols

# --- Model Training ---

def _fit_lgbm(train_X, train_y, valid_X, valid_y, pos_weight):
    model = LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=2.0,
        reg_lambda=5.0,
        min_child_samples=50,
        scale_pos_weight=pos_weight,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        train_X,
        train_y,
        eval_set=[(valid_X, valid_y)],
        eval_metric="binary_logloss",
        callbacks=[],
    )
    return model

def _fit_catboost(train_X, train_y, valid_X, valid_y, pos_weight, cat_features):
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5,
        bootstrap_type='Bernoulli',
        subsample=0.8,
        scale_pos_weight=pos_weight,
        eval_metric='F1',
        random_seed=42,
        thread_count=-1,
        verbose=False,
    )
    model.fit(
        train_X,
        train_y,
        eval_set=(valid_X, valid_y),
        cat_features=cat_features,
        use_best_model=True,
    )
    return model

def _search_best_threshold(y_true, proba, step=0.001):
    thresholds = np.arange(0.2, 0.8, step)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        pred = (proba >= t).astype(np.int8)
        s = f1_score(y_true, pred, average="weighted")
        if s > best_f1:
            best_f1 = s
            best_t = float(t)
    return best_t, best_f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--submit_sample_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cv_folds", type=int, default=3)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    cfg = RunConfig(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        submit_sample_csv=args.submit_sample_csv,
        out_dir=args.out_dir,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
    )

    _safe_makedirs(cfg.out_dir)

    print("Loading data...")
    train_df = _read_csv(cfg.train_csv)
    test_df = _read_csv(cfg.test_csv)
    submit_sample = _read_csv(cfg.submit_sample_csv)
    gc.collect()

    y = train_df["churn_target"].astype(np.int8).values
    pos_weight = (len(y) - np.sum(y)) / np.sum(y)
    print(f"Class imbalance ratio: {pos_weight:.4f}")

    train_df = train_df.drop(columns=["churn_target"])

    print("Feature engineering...")
    train_df, test_df = _prepare_features(train_df, test_df)
    if cfg.use_log1p_features:
        train_df = _add_log1p_features(train_df)
        test_df = _add_log1p_features(test_df)
    gc.collect()

    if "area_id" in train_df.columns:
        print("Target encoding area_id...")
        train_encoded, test_encoded = _target_encoding_oof(train_df, y, test_df, "area_id")
        train_df["area_id_target_enc"] = train_encoded
        test_df["area_id_target_enc"] = test_encoded
        gc.collect()

    train_ids = train_df["user_id"].astype(str).values
    test_ids = test_df["user_id"].astype(str).values
    train_X = train_df.drop(columns=["user_id"])
    test_X = test_df.drop(columns=["user_id"])
    del train_df, test_df
    gc.collect()

    train_X, test_X, const_cols = _drop_constant_columns(train_X, test_X)

    cat_features = []
    for i, col in enumerate(train_X.columns):
        if col in CAT_COLS or col == "area_id":
            train_X[col] = train_X[col].astype(str).fillna("missing")
            test_X[col] = test_X[col].astype(str).fillna("missing")
            cat_features.append(i)

    lgbm_train_X = train_X.copy()
    lgbm_test_X = test_X.copy()
    for col in lgbm_train_X.columns:
        if col in CAT_COLS or col == "area_id":
            lgbm_train_X[col] = lgbm_train_X[col].astype("category")
            lgbm_test_X[col] = lgbm_test_X[col].astype("category")

    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    
    oof_lgbm = np.zeros(train_X.shape[0], dtype=np.float32)
    test_lgbm = np.zeros(test_X.shape[0], dtype=np.float32)
    oof_cat = np.zeros(train_X.shape[0], dtype=np.float32)
    test_cat = np.zeros(test_X.shape[0], dtype=np.float32)

    print(f"Starting {cfg.cv_folds}-fold cross validation...")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_X, y), start=1):
        print(f"--- Fold {fold} ---")
        X_tr, y_tr = train_X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = train_X.iloc[va_idx], y[va_idx]
        X_tr_lgbm, X_va_lgbm = lgbm_train_X.iloc[tr_idx], lgbm_train_X.iloc[va_idx]

        print("Training LightGBM...")
        model_lgbm = _fit_lgbm(X_tr_lgbm, y_tr, X_va_lgbm, y_va, pos_weight)
        oof_lgbm[va_idx] = model_lgbm.predict_proba(X_va_lgbm)[:, 1]
        test_lgbm += model_lgbm.predict_proba(lgbm_test_X)[:, 1] / cfg.cv_folds
        if cfg.save_models:
            joblib.dump(model_lgbm, os.path.join(cfg.out_dir, f"lgbm_fold{fold}.joblib"))
        del model_lgbm
        gc.collect()

        print("Training CatBoost...")
        model_cat = _fit_catboost(X_tr, y_tr, X_va, y_va, pos_weight, cat_features)
        oof_cat[va_idx] = model_cat.predict_proba(X_va)[:, 1]
        test_cat += model_cat.predict_proba(test_X)[:, 1] / cfg.cv_folds
        if cfg.save_models:
            joblib.dump(model_cat, os.path.join(cfg.out_dir, f"cat_fold{fold}.joblib"))
        del model_cat
        gc.collect()

    oof_ensemble = cfg.lgbm_weight * oof_lgbm + cfg.cat_weight * oof_cat
    test_ensemble = cfg.lgbm_weight * test_lgbm + cfg.cat_weight * test_cat

    print("Searching for global best threshold...")
    best_t, best_f1 = _search_best_threshold(y, oof_ensemble)
    print(f"Global Best Threshold: {best_t:.4f}, OOF Weighted F1: {best_f1:.6f}")

    submit = submit_sample.copy()
    submit["user_id"] = test_ids
    submit["churn_target"] = (test_ensemble >= best_t).astype(np.int8)
    submit.to_csv(os.path.join(cfg.out_dir, "submission_v3.csv"), index=False, encoding="utf-8")

    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "oof_weighted_f1": best_f1,
        "best_threshold": best_t,
        "lgbm_weight": cfg.lgbm_weight,
        "cat_weight": cfg.cat_weight,
    }
    with open(os.path.join(cfg.out_dir, "run_meta_v3.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Results saved to {cfg.out_dir}/submission_v3.csv")

if __name__ == "__main__":
    main()
