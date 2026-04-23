## Lab4AI 电信客户流失预测（结构化二分类）

### 目标
用 `train.csv` 训练模型，预测 `test.csv` 中每个 `user_id` 的 `churn_target`（0/1），并按 `submit_sample.csv` 的格式生成提交文件。

---

### 赛题与数据说明

#### 1. 业务背景
本赛题聚焦通信行业用户流失问题。通过分析用户的“历史静态属性”与“动态行为特征”，精准预测用户在观察日期后的 **60 天**内是否会产生流失行为（主动或被动）。

#### 2. 数据文件
- **train.csv** (524 MB): 训练集，含 700,000 条样本。第 197 列为标签 `churn_target`。
- **test.csv** (224 MB): 测试集，含 300,000 条样本。需预测流失概率并转为 0/1 标签。
- **data_dictionary.xlsx**: 核心建模指南，包含 197 个字段的详细业务含义。
- **submit_sample.csv**: 提交模板，包含 `user_id` 和 `churn_target` 两列。

#### 3. 特征模块
数据集特征按业务划分为六大模块：
- **用户基本属性**: 性别、年龄、用户等级、合约/套餐标识等。
- **入网与套餐信息**: 入网渠道、套餐资费、在网时长（online_time）等。
- **终端使用行为**: 上期/常用终端的通信、上网、通话及流量统计。
- **费用明细**: 近 6 个月的总费用、含税费用及各项分项费用。
- **用量与通信行为**: 实际流量、通话时长、短信量、漫游及基站统计。
- **最后活跃日期**: 最后通信、上网、通话、短信的日期（YYYY-MM-DD）。

#### 4. 评估指标
- **核心指标**: **Weighted F1-Score**。
- **精度要求**: 结果精确到小数点后 6 位。
- **校验规则**: 提交行数必须为 300,000 行，`user_id` 必须与 `test.csv` 完全匹配。

---

### 本地训练（Windows 10/11）
如果你想直接在本机训练，推荐用虚拟环境隔离依赖。

- **Python 版本建议**：推荐 **Python 3.10/3.11**。你当前如果是 **Python 3.13**，`lightgbm` 在 Windows 上可能暂时没有对应的预编译包而导致安装失败（这是依赖生态问题，不是代码问题）。

- **一键运行（PowerShell）**：

```powershell
.\run_local.ps1
```

- **一键运行（CMD）**：

```bat
run_local.bat
```

运行完成后提交文件在 `outputs/submission.csv`。

> 如果你本机安装 `lightgbm` 失败：优先确认 Python 版本（建议 3.10/3.11），再升级 pip 后重试；仍失败通常需要安装 “Microsoft C++ Build Tools” 或改用 conda 环境。

### 项目结构

- `scripts/`: 核心训练与预测脚本。
  - `train_and_predict.py`: 标准训练流程脚本。
  - `generate_experiment_log.py`: 实验日志生成工具，汇总 `outputs/` 下的元数据。
- `outputs/`: 存放实验结果、模型文件及提交文件。
  - `exp_001` - `exp_006`: 各个实验版本的详细输出。
- `experiment_log.csv`: 自动汇总的所有实验关键指标（F1, Accuracy, Precision, Recall等）。
- `data_dictionary.xlsx`: 数据字典。

### 安装依赖（手动）

```bash
pip install -r requirements.txt
```

> 如果你只跑 LightGBM（不跑 CatBoost/SHAP/MLflow），也可以手动删掉 `requirements.txt` 里的可选依赖以缩短安装时间。

### 实验日志汇总
如果你运行了多个实验，可以使用以下命令重新生成或更新实验台账：

```bash
python scripts/generate_experiment_log.py
```

### 一键训练 + 预测提交（推荐）

```bash
python scripts/train_and_predict.py ^
  --train_csv train.csv ^
  --test_csv test.csv ^
  --submit_sample_csv submit_sample.csv ^
  --out_dir outputs ^
  --cv_folds 5 ^
  --threshold_step 0.001 ^
  --exp_id exp_001_base ^
  --feature_version fv_base_plus ^
  --exp_log_csv experiment_log.csv ^
  --notes "baseline with oof-global-threshold"
```

运行后会在 `outputs/` 下生成：
- `oof_proba.csv`：训练集 OOF 概率（用于自检/分析）
- `test_proba.csv`：测试集平均概率
- `submission.csv`：最终提交文件（两列：`user_id,churn_target`）
- `run_meta.json`：本次运行的参数与阈值
- `experiment_log.csv`：实验台账（自动追加一行）

### 关键实现点（与赛题对齐）
- **评估指标**: **weighted F1**（与赛题要求完全一致）。
- **训练策略**: **5 折 Stratified CV + OOF 全局阈值搜索**。通过在验证集上搜索最佳 F1 对应的概率切分点，确保预测结果在 0/1 分布上的鲁棒性。
- **特征工程 (Feature Engineering)**:
  - **类别特征处理**: 针对 `join_chl_type` 等高基数类别进行基础编码，并对 `is_* / if_*` 等二分类类别进行显式转换。
  - **日期与时序**: 统一解析所有 `date` 字段，提取“入网时长”、“最后一次活跃距今时间”等关键时间差特征。
  - **缺失值治理**: 对大量缺失列增加“缺失指示器”（Missing Indicator），并统计每个模块（如费用模块、用量模块）的缺失总数。
  - **业务衍生特征**: 
    - **费用趋势**: 近 6 个月总费用的波动情况、各项分项费用（如 `xz_fee`）的占比。
    - **活跃度变化**: 通话时长、流量用量在近期的环比变化。
    - **终端分析**: 分析上期与常用终端的一致性，捕捉“更换终端”潜在的流失信号。
  - **自动化清洗**: 自动检测并剔除 train/test 中的常数列（如 `is_gotone`），减少模型过拟合。

### 冲分实验序列（建议按顺序执行）
1) **LGBM 基线 + OOF 全局阈值**
```bash
python scripts/train_and_predict.py --train_csv train.csv --test_csv test.csv --submit_sample_csv submit_sample.csv --out_dir outputs/exp_001 --exp_id exp_001 --feature_version fv_base_plus --exp_log_csv experiment_log.csv --notes "lgbm baseline + oof threshold"
```

2) **开启 CatBoost 对照并融合**
```bash
python scripts/train_and_predict.py --train_csv train.csv --test_csv test.csv --submit_sample_csv submit_sample.csv --out_dir outputs/exp_002 --use_catboost --blend_lgb_weight 0.5 --exp_id exp_002 --feature_version fv_blend --exp_log_csv experiment_log.csv --notes "lgbm+catboost 0.5 blend"
```

3) **扫描融合权重（0.3/0.4/0.6/0.7）**
- 仅改 `--blend_lgb_weight` 和 `--exp_id`，每次运行后比较 `experiment_log.csv` 的 `oof_f1_weighted` 决定提交版本。
