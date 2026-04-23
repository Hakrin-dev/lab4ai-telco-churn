import argparse
import gc
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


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
class AblationConfig:
    train_csv: str
    test_csv: str
    submit_sample_csv: str
    out_dir: str
    cv_folds: int = 5
    random_state: int = 42
    use_leak_date_te: bool = True
    use_combined_counts: bool = True
    use_log1p_features: bool = True
    max_train_rows: int = 0
    max_test_rows: int = 0


def _safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_csv(path: str, nrows: int = 0) -> pd.DataFrame:
    read_kwargs = {}
    if nrows and nrows > 0:
        read_kwargs["nrows"] = nrows
    try:
        df = pd.read_csv(path, engine="pyarrow", **read_kwargs)
    except Exception:
        df = pd.read_csv(path, **read_kwargs)
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def _coerce_dates(df: pd.DataFrame) -> pd.DataFrame:
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _make_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    na_cnt = df.isna().sum(axis=1)
    df["__na_count"] = na_cnt.astype(np.int16)
    df["__na_ratio"] = (na_cnt / max(1, df.shape[1])).astype(np.float32)
    act_cols = [c for c in ["last_comm_date", "last_onnet_date", "last_call_date", "last_sms_date"] if c in df.columns]
    if act_cols:
        df["__global_activity_nulls"] = df[act_cols].isna().sum(axis=1).astype(np.int8)
    return df


def _make_date_features(df: pd.DataFrame, reference_date: datetime, combined_counts: dict[str, dict] | None) -> pd.DataFrame:
    new_feats = {}
    for c in DATE_COLS:
        if c not in df.columns:
            continue
        new_feats[f"{c}__isnull"] = df[c].isna().astype(np.int8)
        new_feats[f"{c}__month"] = df[c].dt.month.fillna(0).astype(np.int8)
        new_feats[f"{c}__day"] = df[c].dt.day.fillna(0).astype(np.int8)
        new_feats[f"{c}__dow"] = df[c].dt.dayofweek.fillna(-1).astype(np.int8)
        if combined_counts is not None and c in combined_counts:
            new_feats[f"{c}__freq"] = df[c].map(combined_counts[c]).fillna(0).astype(np.int32)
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
    return df.drop(columns=[c for c in DATE_COLS if c in df.columns])


def _make_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    ratios = [
        ("fact_flow", "flow", "usage_efficiency_flow"),
        ("fact_call", "call", "usage_efficiency_call"),
        ("fact_sms", "sms", "usage_efficiency_sms"),
    ]
    for num, den, name in ratios:
        if num in df.columns and den in df.columns:
            new_feats[name] = (df[num] / (df[den] + 1e-9)).astype(np.float32)
    if "total_fee" in df.columns and "main_offer_price" in df.columns:
        new_feats["fee_over_price_ratio"] = (df["total_fee"] / (df["main_offer_price"] + 1e-9)).astype(np.float32)
    if "comm_days" in df.columns:
        new_feats["active_days_ratio"] = (df["comm_days"] / 30.0).astype(np.float32)
    return pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)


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
            new_feats[f"{base}__slope"] = ((df[base] - df[cols[-1]]) / (len(cols) - 1)).astype(np.float32)
    return pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)


def _make_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    usage_deltas = [
        ("most_term_gprs", "most_term_l_gprs", "gprs_delta"),
        ("most_term_yy_dur", "most_term_l_yy_dur", "yy_dur_delta"),
        ("most_term_tx_days", "most_term_l_tx_days", "tx_days_delta"),
    ]
    for curr, prev, name in usage_deltas:
        if curr in df.columns and prev in df.columns:
            new_feats[f"{name}_0_1"] = (df[curr] - df[prev]).astype(np.float32)
            new_feats[f"{name}_ratio"] = (df[curr] / (df[prev] + 1e-9)).astype(np.float32)

    for base in ["total_fee", "total_tax_fee"]:
        if base in df.columns and f"{base}_1" in df.columns:
            new_feats[f"{base}__delta_0_1"] = (df[base] - df[f"{base}_1"]).astype(np.float32)
        if f"{base}_1" in df.columns and f"{base}_2" in df.columns:
            new_feats[f"{base}__delta_1_2"] = (df[f"{base}_1"] - df[f"{base}_2"]).astype(np.float32)

    for prefix in ["last_term", "most_term"]:
        a = f"{prefix}_gprs"
        b = f"{prefix}_l_gprs"
        if a in df.columns and b in df.columns:
            new_feats[f"{prefix}__gprs_delta"] = (df[a] - df[b]).astype(np.float32)
    return pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)


def _add_log1p_features(df: pd.DataFrame) -> pd.DataFrame:
    new_feats = {}
    for c in df.columns:
        if c in ["churn_target", "user_id"]:
            continue
        if not any(k in c for k in ["flow", "gprs", "dur", "num", "fee"]):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        s = df[c]
        if (s.dropna() < 0).any():
            continue
        new_feats[f"{c}__log1p"] = np.log1p(s).astype(np.float32)
    if not new_feats:
        return df
    return pd.concat([df, pd.DataFrame(new_feats, index=df.index)], axis=1)


def _target_encoding_oof(train_s: pd.Series, y: np.ndarray, test_s: pd.Series, n_splits: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_encoded = np.zeros(train_s.shape[0], dtype=np.float32)
    global_mean = float(y.mean())
    s_train = train_s.astype(str)
    s_test = test_s.astype(str)

    for tr_idx, va_idx in skf.split(s_train, y):
        tr_df = pd.DataFrame({"k": s_train.iloc[tr_idx], "y": y[tr_idx]})
        mapping = tr_df.groupby("k")["y"].mean()
        train_encoded[va_idx] = s_train.iloc[va_idx].map(mapping).fillna(global_mean).values

    full_df = pd.DataFrame({"k": s_train, "y": y})
    full_mapping = full_df.groupby("k")["y"].mean()
    test_encoded = s_test.map(full_mapping).fillna(global_mean).values.astype(np.float32)
    return train_encoded, test_encoded


def _drop_constant_columns(train_x: pd.DataFrame, test_x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    nunique = train_x.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        train_x = train_x.drop(columns=const_cols)
        test_x = test_x.drop(columns=const_cols, errors="ignore")
    return train_x, test_x


def _fit_lgbm(train_x, train_y, valid_x, valid_y):
    model = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.03,
        num_leaves=127,
        max_depth=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.5,
        reg_lambda=0.5,
        min_child_samples=20,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(train_x, train_y, eval_set=[(valid_x, valid_y)], eval_metric="binary_logloss", callbacks=[])
    return model


def _fit_catboost(train_x, train_y, valid_x, valid_y, cat_features):
    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=1.5,
        bootstrap_type="Bernoulli",
        subsample=0.9,
        eval_metric="F1",
        random_seed=42,
        thread_count=-1,
        verbose=False,
    )
    model.fit(train_x, train_y, eval_set=(valid_x, valid_y), cat_features=cat_features, use_best_model=True)
    return model


def _fit_xgboost(train_x, train_y, valid_x, valid_y):
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.5,
        reg_lambda=0.5,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(train_x, train_y, eval_set=[(valid_x, valid_y)], verbose=False)
    return model


def _search_best_threshold(y_true, proba, step=0.0005):
    thresholds = np.arange(0.01, 0.99, step)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        pred = (proba >= t).astype(np.int8)
        score = f1_score(y_true, pred, average="weighted")
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t, float(best_f1)


def _optimize_weights(y_true, oof_preds, steps=7):
    best_w, best_f1, best_t = (0.33, 0.33, 0.34), -1.0, 0.5
    for w1 in np.linspace(0, 1, steps):
        for w2 in np.linspace(0, 1 - w1, steps):
            w3 = 1.0 - w1 - w2
            proba = w1 * oof_preds["lgbm"] + w2 * oof_preds["cat"] + w3 * oof_preds["xgb"]
            t, f1 = _search_best_threshold(y_true, proba)
            if f1 > best_f1:
                best_f1, best_t, best_w = f1, t, (float(w1), float(w2), float(w3))
    return best_w, best_t, best_f1


def _prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame, use_combined_counts: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    for c in CAT_COLS:
        if c in train_df.columns:
            all_vals = pd.concat([train_df[c], test_df[c]], axis=0).astype("string")
            cats = pd.Index(all_vals.dropna().unique())
            train_df[c] = pd.Categorical(train_df[c].astype("string"), categories=cats)
            test_df[c] = pd.Categorical(test_df[c].astype("string"), categories=cats)

    train_df = _coerce_dates(train_df)
    test_df = _coerce_dates(test_df)
    all_dates = pd.concat([train_df[c] for c in DATE_COLS if c in train_df.columns] + [test_df[c] for c in DATE_COLS if c in test_df.columns])
    ref_date = all_dates.max()
    train_df = _make_missingness_features(train_df)
    test_df = _make_missingness_features(test_df)

    combined_counts = None
    if use_combined_counts:
        combined_counts = {}
        for c in DATE_COLS:
            if c in train_df.columns and c in test_df.columns:
                combined_series = pd.concat([train_df[c], test_df[c]], axis=0)
                combined_counts[c] = combined_series.value_counts().to_dict()

    train_df = _make_date_features(train_df, ref_date, combined_counts=combined_counts)
    test_df = _make_date_features(test_df, ref_date, combined_counts=combined_counts)
    train_df = _make_ratio_features(train_df)
    test_df = _make_ratio_features(test_df)
    train_df = _make_fee_stats_features(train_df)
    test_df = _make_fee_stats_features(test_df)
    train_df = _make_delta_features(train_df)
    test_df = _make_delta_features(test_df)
    return train_df, test_df


def run_single_experiment(cfg: AblationConfig, exp_id: str) -> dict:
    _safe_makedirs(cfg.out_dir)
    train_df = _read_csv(cfg.train_csv, nrows=cfg.max_train_rows)
    test_df = _read_csv(cfg.test_csv, nrows=cfg.max_test_rows)
    submit_sample = _read_csv(cfg.submit_sample_csv, nrows=cfg.max_test_rows)

    y = train_df["churn_target"].astype(np.int8).values
    train_df = train_df.drop(columns=["churn_target"])
    orig_train_dates = train_df[LEAK_DATE_COLS].copy()
    orig_test_dates = test_df[LEAK_DATE_COLS].copy()

    train_df, test_df = _prepare_features(train_df, test_df, use_combined_counts=cfg.use_combined_counts)
    if cfg.use_log1p_features:
        train_df = _add_log1p_features(train_df)
        test_df = _add_log1p_features(test_df)

    te_cols = ["area_id"]
    if cfg.use_leak_date_te:
        te_cols += LEAK_DATE_COLS
    for col in te_cols:
        if col in train_df.columns:
            t_col = train_df[col]
            v_col = test_df[col]
        elif col in orig_train_dates.columns:
            t_col = orig_train_dates[col]
            v_col = orig_test_dates[col]
        else:
            continue
        tr_enc, te_enc = _target_encoding_oof(t_col, y, v_col, n_splits=cfg.cv_folds, seed=cfg.random_state)
        train_df[f"{col}_target_enc"] = tr_enc
        test_df[f"{col}_target_enc"] = te_enc

    test_ids = test_df["user_id"].astype(str).values
    train_x = train_df.drop(columns=["user_id"])
    test_x = test_df.drop(columns=["user_id"])
    train_x, test_x = _drop_constant_columns(train_x, test_x)

    lgbm_train_x = train_x.copy()
    lgbm_test_x = test_x.copy()
    for col in lgbm_train_x.columns:
        if col in CAT_COLS:
            lgbm_train_x[col] = lgbm_train_x[col].astype("category")
            lgbm_test_x[col] = lgbm_test_x[col].astype("category")

    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    oof_lgbm = np.zeros(train_x.shape[0], dtype=np.float32)
    test_lgbm = np.zeros(test_x.shape[0], dtype=np.float32)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(train_x, y), start=1):
        print(f"[{exp_id}] fold={fold_idx}/{cfg.cv_folds}")
        y_tr = y[tr_idx]
        y_va = y[va_idx]

        x_tr_lgbm, x_va_lgbm = lgbm_train_x.iloc[tr_idx], lgbm_train_x.iloc[va_idx]

        m_lgbm = _fit_lgbm(x_tr_lgbm, y_tr, x_va_lgbm, y_va)
        oof_lgbm[va_idx] = m_lgbm.predict_proba(x_va_lgbm)[:, 1]
        test_lgbm += m_lgbm.predict_proba(lgbm_test_x)[:, 1] / cfg.cv_folds
        gc.collect()

    best_t, best_f1 = _search_best_threshold(y, oof_lgbm)
    test_ensemble = test_lgbm
    submit = submit_sample.copy()
    submit["user_id"] = test_ids
    submit["churn_target"] = (test_ensemble >= best_t).astype(np.int8)
    submit.to_csv(os.path.join(cfg.out_dir, "submission.csv"), index=False, encoding="utf-8")

    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "exp_id": exp_id,
        "config": asdict(cfg),
        "oof_weighted_f1": float(best_f1),
        "best_threshold": float(best_t),
        "best_weights": {"lgbm": 1.0, "cat": 0.0, "xgb": 0.0},
    }
    with open(os.path.join(cfg.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return {"exp_id": exp_id, "oof_f1": float(best_f1), "best_threshold": float(best_t)}


def run_ablation_suite(args) -> None:
    suites = [
        ("A_full", True, True),
        ("B_no_leak_date_te", False, True),
        ("C_no_combined_counts", True, False),
        ("D_no_leak_date_te_no_combined_counts", False, False),
    ]
    rows = []
    for name, use_leak_te, use_combined in suites:
        out_dir = os.path.join(args.out_root, f"ablation_{name}")
        cfg = AblationConfig(
            train_csv=args.train_csv,
            test_csv=args.test_csv,
            submit_sample_csv=args.submit_sample_csv,
            out_dir=out_dir,
            cv_folds=5,
            random_state=42,
            use_leak_date_te=use_leak_te,
            use_combined_counts=use_combined,
            max_train_rows=args.max_train_rows,
            max_test_rows=args.max_test_rows,
        )
        print(f"\n=== Running {name} ===")
        rows.append(run_single_experiment(cfg, exp_id=name))

    a_score = rows[0]["oof_f1"]
    for row in rows:
        row["delta_vs_A"] = float(row["oof_f1"] - a_score)
    report = pd.DataFrame(rows)[["exp_id", "oof_f1", "best_threshold", "delta_vs_A"]]
    report_path = os.path.join(args.out_root, "ablation_report.csv")
    report.to_csv(report_path, index=False, encoding="utf-8")
    print(f"\nSaved: {report_path}")
    print(report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--submit_sample_csv", required=True)
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--max_train_rows", type=int, default=0)
    ap.add_argument("--max_test_rows", type=int, default=0)
    args = ap.parse_args()
    run_ablation_suite(args)


if __name__ == "__main__":
    main()
