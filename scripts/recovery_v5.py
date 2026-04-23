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
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

# --- Configuration & Constants (Must sync with train_v5_aggressive.py) ---

CAT_COLS = ["join_chl_type", "is_permonth_fee", "brand_id", "user_type", "billing_type", "grade", "area_id"]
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

LEAK_DATE_COLS = ["last_comm_date", "last_onnet_date", "last_call_date", "last_sms_date", "join_date", "main_offer_eff_date"]

# --- Helper Functions (Must sync with train_v5_aggressive.py) ---

def _read_csv(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, engine="pyarrow")
    except Exception:
        df = pd.read_csv(path)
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

# --- Aggressive Feature Engineering (Must sync with train_v5_aggressive.py) ---

def _make_date_features(df: pd.DataFrame, reference_date: datetime = None, combined_counts: dict = None) -> pd.DataFrame:
    new_feats = {}
    for c in DATE_COLS:
        if c not in df.columns: continue
        new_feats[f"{c}__isnull"] = df[c].isna().astype(np.int8)
        new_feats[f"{c}__month"] = df[c].dt.month.fillna(0).astype(np.int8)
        new_feats[f"{c}__day"] = df[c].dt.day.fillna(0).astype(np.int8)
        new_feats[f"{c}__dow"] = df[c].dt.dayofweek.fillna(-1).astype(np.int8)
        if combined_counts and c in combined_counts:
            new_feats[f"{c}__freq"] = df[c].map(combined_counts[c]).fillna(0).astype(np.int32)
        if reference_date:
            new_feats[f"{c}__recency"] = (reference_date - df[c]).dt.days.fillna(-1).astype(np.int32)

    def _diff_days(a: str, b: str) -> None:
        if a in df.columns and b in df.columns:
            dd = (df[a] - df[b]).dt.days
            new_feats[f"{a}__minus__{b}__days"] = dd.fillna(-999).astype(np.int32)

    _diff_days("last_comm_date", "last_call_date")
    _diff_days("last_comm_date", "last_onnet_date")
    _diff_days("last_comm_date", "last_sms_date")
    _diff_days("last_call_date", "last_sms_date")
    _diff_days("last_onnet_date", "last_call_date")
    _diff_days("join_date", "main_offer_eff_date")
    _diff_days("most_term_fisrt_date", "last_term_fisrt_date")
    _diff_days("most_term_last_date", "last_term_last_date")
    _diff_days("last_term_last_date", "last_term_fisrt_date")
    _diff_days("most_term_last_date", "most_term_fisrt_date")
    _diff_days("last_comm_date", "join_date")
    _diff_days("last_onnet_date", "join_date")

    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    df = df.drop(columns=[c for c in DATE_COLS if c in df.columns])
    return df

def _make_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    ratios = [("fact_flow", "flow", "usage_efficiency_flow"), ("fact_call", "call", "usage_efficiency_call"), ("fact_sms", "sms", "usage_efficiency_sms")]
    for num, den, name in ratios:
        if num in df.columns and den in df.columns:
            new_feats[name] = (df[num] / (df[den] + 1e-9)).astype(np.float32)
    if "total_fee" in df.columns and "main_offer_price" in df.columns:
        new_feats["fee_over_price_ratio"] = (df["total_fee"] / (df["main_offer_price"] + 1e-9)).astype(np.float32)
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
    usage_deltas = [("most_term_gprs", "most_term_l_gprs", "gprs_delta"), ("most_term_yy_dur", "most_term_l_yy_dur", "yy_dur_delta"), ("most_term_tx_days", "most_term_l_tx_days", "tx_days_delta")]
    for curr, prev, name in usage_deltas:
        if curr in df.columns and prev in df.columns:
            new_feats[f"{name}_0_1"] = (df[curr] - df[prev]).astype(np.float32)
            new_feats[f"{name}_ratio"] = (df[curr] / (df[prev] + 1e-9)).astype(np.float32)
    fee_cols = ["total_fee", "total_tax_fee"]
    for base in fee_cols:
        if base in df.columns and f"{base}_1" in df.columns:
            new_feats[f"{base}__delta_0_1"] = (df[base] - df[f"{base}_1"]).astype(np.float32)
        if f"{base}_1" in df.columns and f"{base}_2" in df.columns:
            new_feats[f"{base}__delta_1_2"] = (df[f"{base}_1"] - df[f"{base}_2"]).astype(np.float32)
    for prefix in ["last_term", "most_term"]:
        a, b = f"{prefix}_gprs", f"{prefix}_l_gprs"
        if a in df.columns and b in df.columns:
            new_feats[f"{prefix}__gprs_delta"] = (df[a] - df[b]).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)
    return df

def _make_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    na_cnt = df.isna().sum(axis=1)
    df["__na_count"] = na_cnt.astype(np.int16)
    df["__na_ratio"] = (na_cnt / max(1, df.shape[1])).astype(np.float32)
    act_cols = ["last_comm_date", "last_onnet_date", "last_call_date", "last_sms_date"]
    df["__global_activity_nulls"] = df[act_cols].isna().sum(axis=1).astype(np.int8)
    return df

def _add_log1p_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    candidates = [c for c in df.columns if c not in ["churn_target", "user_id"] and any(k in c for k in ["flow", "gprs", "dur", "num", "fee"])]
    for c in candidates:
        if not pd.api.types.is_numeric_dtype(df[c]): continue
        s = df[c]
        if (s.dropna() < 0).any(): continue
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
    train_df, test_df = _coerce_dates(train_df), _coerce_dates(test_df)
    ref_date = pd.concat([train_df[c] for c in DATE_COLS if c in train_df.columns] + [test_df[c] for c in DATE_COLS if c in test_df.columns]).max()
    train_df, test_df = _make_missingness_features(train_df), _make_missingness_features(test_df)
    combined_counts = {c: pd.concat([train_df[c], test_df[c]], axis=0).value_counts().to_dict() for c in DATE_COLS if c in train_df.columns}
    train_df, test_df = _make_date_features(train_df, ref_date, combined_counts), _make_date_features(test_df, ref_date, combined_counts)
    train_df, test_df = _make_ratio_features(train_df), _make_ratio_features(test_df)
    train_df, test_df = _make_fee_stats_features(train_df), _make_fee_stats_features(test_df)
    train_df, test_df = _make_delta_features(train_df), _make_delta_features(test_df)
    return train_df, test_df

def _target_encoding_oof(train_X, y, test_X, col):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_encoded, test_encoded = np.zeros(train_X.shape[0], dtype=np.float32), np.zeros(test_X.shape[0], dtype=np.float32)
    global_mean = y.mean()
    s_train, s_test = train_X[col].astype(str), test_X[col].astype(str)
    for tr_idx, va_idx in skf.split(train_X, y):
        mapping = pd.DataFrame({col: s_train.iloc[tr_idx], 'y': y[tr_idx]}).groupby(col)['y'].mean()
        train_encoded[va_idx] = s_train.iloc[va_idx].map(mapping).fillna(global_mean).values
    full_mapping = pd.DataFrame({col: s_train, 'y': y}).groupby(col)['y'].mean()
    test_encoded = s_test.map(full_mapping).fillna(global_mean).values
    return train_encoded, test_encoded

def _search_best_threshold(y_true, proba, step=0.0005):
    thresholds = np.arange(0.01, 0.99, step)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        pred = (proba >= t).astype(np.int8)
        s = f1_score(y_true, pred, average="weighted")
        if s > best_f1: best_f1, best_t = s, float(t)
    return best_t, best_f1

def _optimize_weights(y_true, oof_preds, steps=21):
    best_w, best_f1, best_t = (0.33, 0.33, 0.34), -1.0, 0.5
    for w1 in np.linspace(0, 1, steps):
        for w2 in np.linspace(0, 1 - w1, steps):
            w3 = 1.0 - w1 - w2
            p = w1 * oof_preds['lgbm'] + w2 * oof_preds['cat'] + w3 * oof_preds['xgb']
            t, f1 = _search_best_threshold(y_true, p)
            if f1 > best_f1: best_f1, best_w, best_t = f1, (w1, w2, w3), t
    return best_w, best_t, best_f1

def main():
    out_dir = "outputs_v5_agg"
    print("Loading data...")
    train_df = _read_csv("train.csv")
    test_df = _read_csv("test.csv")
    y = train_df["churn_target"].astype(np.int8).values
    train_df = train_df.drop(columns=["churn_target"])

    print("Replicating feature engineering...")
    orig_train_dates, orig_test_dates = train_df[LEAK_DATE_COLS].copy(), test_df[LEAK_DATE_COLS].copy()
    train_df, test_df = _prepare_features(train_df, test_df)
    train_df, test_df = _add_log1p_features(train_df), _add_log1p_features(test_df)
    
    for col in ["area_id"] + LEAK_DATE_COLS:
        t_col = train_df[col] if col in train_df.columns else orig_train_dates[col]
        v_col = test_df[col] if col in test_df.columns else orig_test_dates[col]
        tr_enc, te_enc = _target_encoding_oof(pd.DataFrame({col: t_col}), y, pd.DataFrame({col: v_col}), col)
        train_df[f"{col}_target_enc"], test_df[f"{col}_target_enc"] = tr_enc, te_enc
    
    train_ids, test_ids = train_df["user_id"].astype(str).values, test_df["user_id"].astype(str).values
    train_X, test_X = train_df.drop(columns=["user_id"]), test_df.drop(columns=["user_id"])
    del train_df, test_df; gc.collect()

    # Model data preparation
    lgbm_train_X = train_X.copy(); lgbm_test_X = test_X.copy()
    for col in CAT_COLS:
        if col in lgbm_train_X.columns:
            lgbm_train_X[col] = lgbm_train_X[col].astype(str).fillna("missing").astype("category")
            lgbm_test_X[col] = lgbm_test_X[col].astype(str).fillna("missing").astype("category")
    
    # CatBoost specific preparation (fixing NaN in categorical features)
    for col in CAT_COLS:
        if col in train_X.columns:
            train_X[col] = train_X[col].astype(str).fillna("missing")
            test_X[col] = test_X[col].astype(str).fillna("missing")
    
    xgb_train_X = train_X.copy(); xgb_test_X = test_X.copy()
    for col in CAT_COLS:
        if col in xgb_train_X.columns:
            # Safely convert to string first to avoid Categorical setitem errors
            s_train = xgb_train_X[col].astype(str)
            s_test = xgb_test_X[col].astype(str)
            mapping = {val: i for i, val in enumerate(s_train.unique())}
            xgb_train_X[col] = s_train.map(mapping).astype(np.int32)
            xgb_test_X[col] = s_test.map(mapping).fillna(-1).astype(np.int32)

    print("Generating OOF and Test predictions...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgbm, oof_cat, oof_xgb = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    test_lgbm, test_cat, test_xgb = np.zeros(len(test_X)), np.zeros(len(test_X)), np.zeros(len(test_X))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_X, y), 1):
        print(f"--- Fold {fold} ---")
        lgbm = joblib.load(f"{out_dir}/lgbm_fold{fold}.joblib")
        cat = joblib.load(f"{out_dir}/cat_fold{fold}.joblib")
        xgb = joblib.load(f"{out_dir}/xgb_fold{fold}.joblib")
        
        # --- 强制对齐特征列表 ---
        train_features = lgbm.booster_.feature_name()
        
        # 1. 补齐缺失列
        for col in train_features:
            if col not in lgbm_train_X.columns:
                lgbm_train_X[col] = 0
                lgbm_test_X[col] = 0
            if col not in train_X.columns:
                train_X[col] = 0
                test_X[col] = 0
            if col not in xgb_train_X.columns:
                xgb_train_X[col] = 0
                xgb_test_X[col] = 0
        
        # 2. 剔除多余列并排序对齐
        X_va_lgbm_fold = lgbm_train_X.iloc[va_idx][train_features]
        X_test_lgbm_fold = lgbm_test_X[train_features]
        
        X_va_fold = train_X.iloc[va_idx][train_features]
        X_test_fold = test_X[train_features]
        
        X_va_xgb_fold = xgb_train_X.iloc[va_idx][train_features]
        X_test_xgb_fold = xgb_test_X[train_features]
        # ----------------------
        
        oof_lgbm[va_idx] = lgbm.predict_proba(X_va_lgbm_fold)[:, 1]
        oof_cat[va_idx] = cat.predict_proba(X_va_fold)[:, 1]
        oof_xgb[va_idx] = xgb.predict_proba(X_va_xgb_fold)[:, 1]
        
        test_lgbm += lgbm.predict_proba(X_test_lgbm_fold)[:, 1] / 5
        test_cat += cat.predict_proba(X_test_fold)[:, 1] / 5
        test_xgb += xgb.predict_proba(X_test_xgb_fold)[:, 1] / 5

    print("Optimizing ensemble weights and threshold...")
    oof_preds = {'lgbm': oof_lgbm, 'cat': oof_cat, 'xgb': oof_xgb}
    best_w, best_t, best_f1 = _optimize_weights(y, oof_preds)
    
    w_lgbm, w_cat, w_xgb = best_w
    print(f"Optimal Weights: LGBM={w_lgbm:.2f}, Cat={w_cat:.2f}, XGB={w_xgb:.2f}")
    print(f"Global Best Threshold: {best_t:.4f}, OOF Weighted F1: {best_f1:.6f}")

    test_ensemble = w_lgbm * test_lgbm + w_cat * test_cat + w_xgb * test_xgb
    submit = pd.read_csv("submit_sample.csv")
    submit["user_id"], submit["churn_target"] = test_ids, (test_ensemble >= best_t).astype(np.int8)
    submit.to_csv(f"{out_dir}/submission_v5_recovered.csv", index=False)

    meta = {"created_at": datetime.utcnow().isoformat() + "Z", "oof_weighted_f1": best_f1, "best_threshold": best_t, "best_weights": {"lgbm": w_lgbm, "cat": w_cat, "xgb": w_xgb}}
    with open(f"{out_dir}/run_meta_v5_agg.json", "w") as f: json.dump(meta, f, indent=2)
    print("DONE! Meta and Submission files generated in outputs_v5_agg/")

if __name__ == "__main__":
    main()
