import os
import json
import csv
from datetime import datetime
from pathlib import Path

# ====================== 配置（不用改，直接用）======================
OUTPUT_ROOT = "outputs"
LOG_FILE = os.path.join(OUTPUT_ROOT, "experiment_log.csv")
HEADER = [
    "exp_id",
    "timestamp",
    "cv_f1_weighted",
    "blend_lgb_weight",
    "use_catboost",
    "out_dir",
    "notes"
]
# =================================================================

def main():
    experiments = []
    base_path = Path(OUTPUT_ROOT)
    
    # 自动扫描所有 exp_ 开头的实验文件夹
    for exp_dir in sorted(base_path.glob("exp_*")):
        if not exp_dir.is_dir():
            continue
        
        exp_id = exp_dir.name
        meta_path = exp_dir / "run_meta.json"
        
        # 读取实验元数据
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except:
            print(f"⚠️  跳过 {exp_id}：无元数据")
            continue
        
        # 自动提取关键信息
        cv_score = meta.get("cv_f1_weighted", "")
        blend_weight = meta.get("blend_lgb_weight", 1.0)
        use_catboost = meta.get("use_catboost", False)
        timestamp = meta.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        experiments.append({
            "exp_id": exp_id,
            "timestamp": timestamp,
            "cv_f1_weighted": cv_score,
            "blend_lgb_weight": blend_weight,
            "use_catboost": use_catboost,
            "out_dir": str(exp_dir),
            "notes": f"自动生成 | LGB权重={blend_weight} | CatBoost={use_catboost}"
        })

    # 写入 CSV 日志
    with open(LOG_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(experiments)

    print(f"✅ 成功生成实验日志：{LOG_FILE}")
    print(f"📊 共收录 {len(experiments)} 个实验")

if __name__ == "__main__":
    main()