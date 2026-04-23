import argparse
import atexit
import gc
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb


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


@dataclass
class ModeConfig:
    name: str
    out_dir: str
    use_leak_date_te: bool
    use_combined_counts: bool
    te_m: float
    cv_mode: str  # random|time
    use_gpu: bool
    gpu_device_id: int
    gpu_platform_id: int


def _release_process_memory() -> None:
    gc.collect()
    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
        except Exception:
            pass


atexit.register(_release_process_memory)


def _safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_csv(path: str, nrows: int = 0) -> pd.DataFrame:
    read_kwargs = {}
    if nrows and nrows > 0:
        read_kwargs["nrows"] = nrows
    try:
        return pd.read_csv(path, engine="pyarrow", **read_kwargs)
    except Exception:
        return pd.read_csv(path, **read_kwargs)


def _coerce_dates(df: pd.DataFrame) -> pd.DataFrame:
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _add_basic_features(df: pd.DataFrame, ref_date: pd.Timestamp, count_map: dict[str, dict] | None) -> pd.DataFrame:
    out = df.copy()
    for c in DATE_COLS:
        if c not in out.columns:
            continue
        out[f"{c}__isnull"] = out[c].isna().astype(np.int8)
        out[f"{c}__month"] = out[c].dt.month.fillna(0).astype(np.int8)
        out[f"{c}__day"] = out[c].dt.day.fillna(0).astype(np.int8)
        out[f"{c}__dow"] = out[c].dt.dayofweek.fillna(-1).astype(np.int8)
        out[f"{c}__is_month_end"] = out[c].dt.is_month_end.fillna(False).astype(np.int8)
        out[f"{c}__recency"] = (ref_date - out[c]).dt.days.fillna(-1).astype(np.int32)
        if count_map is not None and c in count_map:
            out[f"{c}__freq"] = out[c].map(count_map[c]).fillna(0).astype(np.float32)

    if {"last_comm_date", "join_date"}.issubset(out.columns):
        out["last_comm_minus_join_days"] = (out["last_comm_date"] - out["join_date"]).dt.days.fillna(-999).astype(np.int32)
    if {"last_call_date", "last_sms_date"}.issubset(out.columns):
        out["last_call_minus_sms_days"] = (out["last_call_date"] - out["last_sms_date"]).dt.days.fillna(-999).astype(np.int32)

    eps = 1e-6
    if {"fact_flow", "flow"}.issubset(out.columns):
        out["usage_efficiency_flow"] = (out["fact_flow"] / (out["flow"] + eps)).astype(np.float32)
    if {"fact_call", "call"}.issubset(out.columns):
        out["usage_efficiency_call"] = (out["fact_call"] / (out["call"] + eps)).astype(np.float32)
    if {"fact_sms", "sms"}.issubset(out.columns):
        out["usage_efficiency_sms"] = (out["fact_sms"] / (out["sms"] + eps)).astype(np.float32)

    na_cnt = out.isna().sum(axis=1)
    out["__na_count"] = na_cnt.astype(np.int16)
    out["__na_ratio"] = (na_cnt / max(1, out.shape[1])).astype(np.float32)

    for base in ["total_fee", "total_tax_fee"]:
        cols = [base] + [f"{base}_{i}" for i in range(1, 7)]
        cols = [c for c in cols if c in out.columns]
        if len(cols) > 1:
            out[f"{base}__mean"] = out[cols].mean(axis=1).astype(np.float32)
            out[f"{base}__std"] = out[cols].std(axis=1).fillna(0).astype(np.float32)

    return out


def _fit_category_vocab(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train_df.copy()
    test = test_df.copy()
    for c in CAT_COLS:
        if c in train.columns:
            all_vals = pd.concat([train[c], test[c]], axis=0).astype("string")
            cats = pd.Index(all_vals.dropna().unique())
            train[c] = pd.Categorical(train[c].astype("string"), categories=cats)
            test[c] = pd.Categorical(test[c].astype("string"), categories=cats)
    return train, test


def _make_cv_folds(y: np.ndarray, cv_mode: str, seed: int, n_splits: int, sort_key: pd.Series | None = None):
    n = len(y)
    idx = np.arange(n)
    if cv_mode == "random":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(skf.split(idx, y))

    if sort_key is None:
        raise ValueError("sort_key is required for time CV")
    order = np.argsort(sort_key.fillna(pd.Timestamp.min).values.astype("datetime64[ns]"))
    bins = np.array_split(order, n_splits)
    folds = []
    for i in range(n_splits):
        va_idx = bins[i]
        tr_idx = np.concatenate([bins[j] for j in range(n_splits) if j != i])
        folds.append((tr_idx, va_idx))
    return folds


def _smoothed_te_oof(train_s: pd.Series, test_s: pd.Series, y: np.ndarray, folds, m: float) -> tuple[np.ndarray, np.ndarray]:
    tr = train_s.astype(str)
    te = test_s.astype(str)
    global_mean = float(y.mean())
    oof = np.zeros(len(tr), dtype=np.float32)

    for tr_idx, va_idx in folds:
        tr_df = pd.DataFrame({"k": tr.iloc[tr_idx], "y": y[tr_idx]})
        agg = tr_df.groupby("k")["y"].agg(["sum", "count"])
        mapping = (agg["sum"] + m * global_mean) / (agg["count"] + m)
        oof[va_idx] = tr.iloc[va_idx].map(mapping).fillna(global_mean).values.astype(np.float32)

    full_df = pd.DataFrame({"k": tr, "y": y})
    full_agg = full_df.groupby("k")["y"].agg(["sum", "count"])
    full_mapping = (full_agg["sum"] + m * global_mean) / (full_agg["count"] + m)
    test_enc = te.map(full_mapping).fillna(global_mean).values.astype(np.float32)
    return oof, test_enc


def _search_threshold_two_stage(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    def _scan(lo: float, hi: float, step: float):
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(lo, hi + 1e-12, step):
            pred = (proba >= t).astype(np.int8)
            score = f1_score(y_true, pred, average="weighted")
            if score > best_f1:
                best_f1, best_t = score, float(t)
        return best_t, best_f1

    t1, _ = _scan(0.05, 0.95, 0.005)
    lo, hi = max(0.01, t1 - 0.02), min(0.99, t1 + 0.02)
    t2, f2 = _scan(lo, hi, 0.0005)
    return t2, float(f2)


def _fit_lgbm(x_tr, y_tr, x_va, y_va, use_gpu: bool, gpu_device_id: int, gpu_platform_id: int):
    params = dict(
        n_estimators=900,
        learning_rate=0.03,
        num_leaves=96,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.5,
        reg_lambda=1.0,
        min_child_samples=25,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    if use_gpu:
        params.update(
            {
                "device": "gpu",
                "max_bin": 63,
                "gpu_device_id": gpu_device_id,
                "gpu_platform_id": gpu_platform_id,
            }
        )
    model = LGBMClassifier(**params)
    model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="binary_logloss", callbacks=[])
    return model


def _fit_catboost(x_tr, y_tr, x_va, y_va, cat_idx, use_gpu: bool, gpu_device_id: int):
    params = dict(
        iterations=800,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=2.0,
        eval_metric="Logloss",
        random_seed=42,
        thread_count=-1,
        verbose=False,
    )
    if use_gpu:
        params.update(
            {
                "task_type": "GPU",
                "devices": str(gpu_device_id),
                "gpu_ram_part": 0.9,
            }
        )
    model = CatBoostClassifier(**params)
    model.fit(x_tr, y_tr, eval_set=(x_va, y_va), cat_features=cat_idx, use_best_model=True)
    return model


def _fit_xgb(x_tr, y_tr, x_va, y_va, use_gpu: bool, gpu_device_id: int):
    dtrain = xgb.DMatrix(x_tr, label=y_tr)
    dvalid = xgb.DMatrix(x_va, label=y_va)
    params = dict(
        booster="gbtree",
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.5,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        nthread=-1,
        tree_method="hist",
    )
    if use_gpu:
        params.update(
            {
                "device": f"cuda:{gpu_device_id}",
            }
        )
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=800,
        evals=[(dvalid, "valid")],
        verbose_eval=False,
    )
    return booster


def run_mode(train_raw: pd.DataFrame, test_raw: pd.DataFrame, submit_sample: pd.DataFrame, mode: ModeConfig, seed: int, folds_num: int):
    _safe_makedirs(mode.out_dir)
    train_df = train_raw.copy()
    test_df = test_raw.copy()
    y = train_df["churn_target"].astype(np.int8).values
    train_df = train_df.drop(columns=["churn_target"])

    train_df, test_df = _fit_category_vocab(train_df, test_df)
    train_df = _coerce_dates(train_df)
    test_df = _coerce_dates(test_df)
    ref_date = pd.concat([train_df[c] for c in DATE_COLS if c in train_df.columns] + [test_df[c] for c in DATE_COLS if c in test_df.columns]).max()

    count_map = None
    if mode.use_combined_counts:
        count_map = {}
        for c in DATE_COLS:
            if c in train_df.columns and c in test_df.columns:
                count_map[c] = pd.concat([train_df[c], test_df[c]], axis=0).value_counts().to_dict()

    orig_train_dates = train_df[LEAK_DATE_COLS].copy()
    orig_test_dates = test_df[LEAK_DATE_COLS].copy()
    train_df = _add_basic_features(train_df, ref_date, count_map)
    test_df = _add_basic_features(test_df, ref_date, count_map)

    for c in DATE_COLS:
        if c in train_df.columns:
            train_df = train_df.drop(columns=[c])
        if c in test_df.columns:
            test_df = test_df.drop(columns=[c])

    sort_key = orig_train_dates["last_comm_date"] if "last_comm_date" in orig_train_dates.columns else None
    folds = _make_cv_folds(y, mode.cv_mode, seed, folds_num, sort_key=sort_key)

    te_cols = ["area_id"]
    if mode.use_leak_date_te:
        te_cols += LEAK_DATE_COLS

    for col in te_cols:
        if col in train_df.columns:
            tr_s = train_df[col]
            te_s = test_df[col]
        elif col in orig_train_dates.columns:
            tr_s = orig_train_dates[col]
            te_s = orig_test_dates[col]
        else:
            continue
        oof_te, test_te = _smoothed_te_oof(tr_s, te_s, y, folds, m=mode.te_m)
        train_df[f"{col}_te_m{int(mode.te_m)}"] = oof_te
        test_df[f"{col}_te_m{int(mode.te_m)}"] = test_te

    test_ids = test_df["user_id"].astype(str).values
    train_x = train_df.drop(columns=["user_id"])
    test_x = test_df.drop(columns=["user_id"])

    nunique = train_x.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        train_x = train_x.drop(columns=const_cols)
        test_x = test_x.drop(columns=const_cols, errors="ignore")

    cat_idx = []
    for i, col in enumerate(train_x.columns):
        if col in CAT_COLS:
            train_x[col] = train_x[col].astype(str).fillna("missing")
            test_x[col] = test_x[col].astype(str).fillna("missing")
            cat_idx.append(i)

    lgbm_train = train_x.copy()
    lgbm_test = test_x.copy()
    for c in CAT_COLS:
        if c in lgbm_train.columns:
            lgbm_train[c] = lgbm_train[c].astype("category")
            lgbm_test[c] = lgbm_test[c].astype("category")

    xgb_train = train_x.copy()
    xgb_test = test_x.copy()
    for c in CAT_COLS:
        if c in xgb_train.columns:
            mapping = {v: i for i, v in enumerate(xgb_train[c].astype(str).unique())}
            xgb_train[c] = xgb_train[c].astype(str).map(mapping).astype(np.int32)
            xgb_test[c] = xgb_test[c].astype(str).map(mapping).fillna(-1).astype(np.int32)
    xgb_train_np = xgb_train.to_numpy(dtype=np.float32, copy=False)
    xgb_test_np = xgb_test.to_numpy(dtype=np.float32, copy=False)

    oof_lgb = np.zeros(len(train_x), dtype=np.float32)
    oof_cat = np.zeros(len(train_x), dtype=np.float32)
    oof_xgb = np.zeros(len(train_x), dtype=np.float32)
    te_lgb = np.zeros(len(test_x), dtype=np.float32)
    te_cat = np.zeros(len(test_x), dtype=np.float32)
    te_xgb = np.zeros(len(test_x), dtype=np.float32)

    for tr_idx, va_idx in folds:
        x_tr, y_tr = train_x.iloc[tr_idx], y[tr_idx]
        x_va, y_va = train_x.iloc[va_idx], y[va_idx]

        m_lgb = _fit_lgbm(
            lgbm_train.iloc[tr_idx],
            y_tr,
            lgbm_train.iloc[va_idx],
            y_va,
            use_gpu=mode.use_gpu,
            gpu_device_id=mode.gpu_device_id,
            gpu_platform_id=mode.gpu_platform_id,
        )
        oof_lgb[va_idx] = m_lgb.predict_proba(lgbm_train.iloc[va_idx])[:, 1]
        te_lgb += m_lgb.predict_proba(lgbm_test)[:, 1] / folds_num

        m_cat = _fit_catboost(
            x_tr,
            y_tr,
            x_va,
            y_va,
            cat_idx,
            use_gpu=mode.use_gpu,
            gpu_device_id=mode.gpu_device_id,
        )
        oof_cat[va_idx] = m_cat.predict_proba(x_va)[:, 1]
        te_cat += m_cat.predict_proba(test_x)[:, 1] / folds_num

        m_xgb = _fit_xgb(
            xgb_train_np[tr_idx],
            y_tr,
            xgb_train_np[va_idx],
            y_va,
            use_gpu=mode.use_gpu,
            gpu_device_id=mode.gpu_device_id,
        )
        dvalid_pred = xgb.DMatrix(xgb_train_np[va_idx])
        dtest_pred = xgb.DMatrix(xgb_test_np)
        oof_xgb[va_idx] = m_xgb.predict(dvalid_pred).astype(np.float32)
        te_xgb += m_xgb.predict(dtest_pred).astype(np.float32) / folds_num

    # second-layer stacking
    stack_train = np.column_stack([oof_lgb, oof_cat, oof_xgb])
    stack_test = np.column_stack([te_lgb, te_cat, te_xgb])
    stacker = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    stacker.fit(stack_train, y)
    oof_stack = stacker.predict_proba(stack_train)[:, 1].astype(np.float32)
    test_stack = stacker.predict_proba(stack_test)[:, 1].astype(np.float32)

    best_t, best_f1 = _search_threshold_two_stage(y, oof_stack)
    pred_test = (test_stack >= best_t).astype(np.int8)

    submit = submit_sample.copy()
    submit["user_id"] = test_ids
    submit["churn_target"] = pred_test
    submit.to_csv(os.path.join(mode.out_dir, "submission.csv"), index=False, encoding="utf-8")

    with open(os.path.join(mode.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.utcnow().isoformat() + "Z",
                "mode": mode.name,
                "cv_mode": mode.cv_mode,
                "oof_weighted_f1": float(best_f1),
                "best_threshold": float(best_t),
                "te_m": mode.te_m,
                "use_leak_date_te": mode.use_leak_date_te,
                "use_combined_counts": mode.use_combined_counts,
                "use_gpu": mode.use_gpu,
                "gpu_device_id": mode.gpu_device_id,
                "gpu_platform_id": mode.gpu_platform_id,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {"mode": mode.name, "cv_mode": mode.cv_mode, "oof_f1": float(best_f1), "best_threshold": float(best_t), "out_dir": mode.out_dir}


def main():
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--train_csv", required=True)
        ap.add_argument("--test_csv", required=True)
        ap.add_argument("--submit_sample_csv", required=True)
        ap.add_argument("--out_root", default="outputs")
        ap.add_argument("--cv_folds", type=int, default=5)
        ap.add_argument("--seed", type=int, default=42)
        ap.add_argument("--te_m_aggressive", type=float, default=20.0)
        ap.add_argument("--te_m_robust", type=float, default=80.0)
        ap.add_argument("--max_train_rows", type=int, default=0)
        ap.add_argument("--max_test_rows", type=int, default=0)
        ap.add_argument("--use_gpu", action="store_true", help="Enable GPU for LightGBM/CatBoost/XGBoost")
        ap.add_argument("--gpu_device_id", type=int, default=0, help="GPU device index")
        ap.add_argument("--gpu_platform_id", type=int, default=0, help="OpenCL platform index for LightGBM")
        args = ap.parse_args()

        train_raw = _read_csv(args.train_csv, nrows=args.max_train_rows)
        test_raw = _read_csv(args.test_csv, nrows=args.max_test_rows)
        submit_sample = _read_csv(args.submit_sample_csv, nrows=args.max_test_rows)

        aggressive = ModeConfig(
            name="aggressive",
            out_dir=os.path.join(args.out_root, "exp_v6_aggressive"),
            use_leak_date_te=True,
            use_combined_counts=True,
            te_m=args.te_m_aggressive,
            cv_mode="random",
            use_gpu=args.use_gpu,
            gpu_device_id=args.gpu_device_id,
            gpu_platform_id=args.gpu_platform_id,
        )
        robust = ModeConfig(
            name="robust",
            out_dir=os.path.join(args.out_root, "exp_v6_robust"),
            use_leak_date_te=False,
            use_combined_counts=False,
            te_m=args.te_m_robust,
            cv_mode="time",
            use_gpu=args.use_gpu,
            gpu_device_id=args.gpu_device_id,
            gpu_platform_id=args.gpu_platform_id,
        )

        res_aggr = run_mode(train_raw, test_raw, submit_sample, aggressive, seed=args.seed, folds_num=args.cv_folds)
        res_rob = run_mode(train_raw, test_raw, submit_sample, robust, seed=args.seed, folds_num=args.cv_folds)

        compare = {
            "created_at": datetime.utcnow().isoformat() + "Z",
            "random_cv": {"oof_f1": res_aggr["oof_f1"], "best_threshold": res_aggr["best_threshold"], "submission": os.path.join(res_aggr["out_dir"], "submission.csv")},
            "time_like_cv": {"oof_f1": res_rob["oof_f1"], "best_threshold": res_rob["best_threshold"], "submission": os.path.join(res_rob["out_dir"], "submission.csv")},
            "recommended_for_public": os.path.join(res_aggr["out_dir"], "submission.csv"),
            "recommended_for_private": os.path.join(res_rob["out_dir"], "submission.csv"),
            "reason": "aggressive includes leak-sensitive signals for leaderboard attack; robust reduces leakage risk and uses time-like CV for generalization.",
        }
        compare_path = os.path.join(args.out_root, "exp_v6_compare.json")
        with open(compare_path, "w", encoding="utf-8") as f:
            json.dump(compare, f, ensure_ascii=False, indent=2)

        print(json.dumps(compare, ensure_ascii=False, indent=2))
        print(f"SUGGEST_PUBLIC={compare['recommended_for_public']}")
        print(f"SUGGEST_PRIVATE={compare['recommended_for_private']}")
    finally:
        _release_process_memory()


if __name__ == "__main__":
    main()
