import json
import pandas as pd
from pathlib import Path

def generate_log():
    output_dir = Path(r"c:\Users\hankairun\Desktop\Lab4AI\outputs")
    exp_dirs = sorted([d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("exp_")])
    
    # We only want exp_001 to exp_006 as requested, but let's include all exp_* found
    # to be helpful, unless they are too many. The user asked for 001 to 006.
    target_exps = [f"exp_{i:03d}" for i in range(1, 7)]
    exp_dirs = [d for d in exp_dirs if d.name in target_exps]

    all_data = []
    for exp_dir in exp_dirs:
        meta_path = exp_dir / "run_meta.json"
        if not meta_path.exists():
            print(f"Warning: {meta_path} not found.")
            continue
            
        with open(meta_path, "r") as f:
            data = json.load(f)
            
        # Flatten the dictionary
        row = {
            "experiment_name": exp_dir.name,
            "exp_id_meta": data.get("config", {}).get("exp_id"),
            "created_at": data.get("created_at"),
            "model_family": data.get("model_family"),
            "use_catboost": data.get("config", {}).get("use_catboost"),
            "weighted_f1": data.get("oof_metrics_at_selected_threshold", {}).get("weighted_f1"),
            "macro_f1": data.get("oof_metrics_at_selected_threshold", {}).get("macro_f1"),
            "precision": data.get("oof_metrics_at_selected_threshold", {}).get("precision_weighted"),
            "recall": data.get("oof_metrics_at_selected_threshold", {}).get("recall_weighted"),
            "accuracy": data.get("oof_metrics_at_selected_threshold", {}).get("accuracy"),
            "global_threshold": data.get("global_threshold_oof_best"),
        }
        
        # Add any other interesting config params
        config = data.get("config", {})
        for k, v in config.items():
            if k not in ["exp_id", "out_dir", "exp_log_csv"]:
                row[f"cfg_{k}"] = v
                
        all_data.append(row)
    
    if all_data:
        df = pd.DataFrame(all_data)
        # Reorder columns to put experiment_name first
        cols = ["experiment_name", "exp_id_meta"] + [c for c in df.columns if c not in ["experiment_name", "exp_id_meta"]]
        df = df[cols]
        
        output_path = output_dir / "experiment_log.csv"
        df.to_csv(output_path, index=False)
        print(f"Successfully generated experiment log at {output_path}")
        print(df.to_string())
    else:
        print("No experiment data found.")

if __name__ == "__main__":
    generate_log()
