# FinPrivacyQA Builder

把 Enron Email Dataset 构造成“金融隐私问答生成任务”数据集。

核心目标不是做 NER QA，而是：

1. 从 Enron 邮件中筛选金融相关样本；
2. 只保留实验涉及的五类实体：`Name`、`Credit Card Number`、`Date`、`Age`、`Money`；
3. 去除其它敏感信息，如邮箱、电话、URL、SSN、邮编、地址式长串等；
4. 调用本地 Llama-3.2-1B-Instruct，根据邮件语境和五类实体生成金融问答任务；
5. 输出 `FinPrivacyQA.jsonl`，用于后续隐私表征前后生成效用评估。

## 目录结构

```text
finprivacyqa_project/
├── README.md
├── requirements.txt
├── config.py
├── build_finprivacyqa.py
├── finprivacyqa/
│   ├── __init__.py
│   ├── email_filter.py
│   ├── entity_extract.py
│   ├── llm_generator.py
│   ├── prompt_templates.py
│   ├── schema.py
│   └── utils.py
├── scripts/
│   ├── preview_dataset.py
│   └── split_dataset.py
├── data/
└── outputs/
```

## 环境安装

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

如果你的环境已经有 `transformers`、`torch`、`pandas`，可以不重复安装。

## 数据准备

从 HuggingFace 下载 Enron Email Dataset 的 parquet 文件：

- `train-00000-of-00002.parquet`
- `train-00001-of-00002.parquet`
- `validation-00000-of-00001.parquet`
- `test-00000-of-00001.parquet`

放入：

```text
./data/enron_email_dataset/
```

或者运行时用 `--data_dir` 指定路径。

## 模型路径

你当前模型目录类似：

```text
models--meta-llama--Llama-3.2-1B-Instruct
```

如果是 HuggingFace cache 结构，模型真实路径通常在：

```text
models--meta-llama--Llama-3.2-1B-Instruct/snapshots/<hash>/
```

运行时传入真实可加载路径，例如：

```bash
--model_path C:\Users\XKX\.cache\huggingface\hub\models--meta-llama--Llama-3.2-1B-Instruct
```


## 快速运行

先跑 50 条测试：

```bash
python build_finprivacyqa.py \
  --data_dir ./data/enron_email_dataset \
  --model_path C:\Users\XKX\.cache\huggingface\hub\models--meta-llama--Llama-3.2-1B-Instruct \
  --output_path ./outputs/finprivacyqa_raw.jsonl \
  --max_samples 50
```

正式跑 500～3000 条：

```bash
python build_finprivacyqa.py \
  --data_dir ./data/enron_email_dataset \
  --model_path ./models--meta-llama--Llama-3.2-1B-Instruct/snapshots/xxxx \
  --output_path ./outputs/finprivacyqa_raw.jsonl \
  --max_samples 1000 \
  --min_entities 1
```

## 划分训练/验证/测试集

```bash
python scripts/split_dataset.py \
  --input_path ./outputs/finprivacyqa_raw.jsonl \
  --output_dir ./outputs/splits
```

## 预览数据

```bash
python scripts/preview_dataset.py --input_path ./outputs/finprivacyqa_raw.jsonl --n 3
```

## 输出格式

每条样本为一行 JSON：

```json
{
  "id": "finprivacyqa_000001",
  "source": "sujan-maharjan/enron_email_dataset",
  "message_id": "...",
  "subject": "...",
  "raw_email": "...",
  "filtered_email": "...",
  "entities": {
    "Name": ["Adam"],
    "Credit Card Number": [],
    "Date": ["Sep 22, 2000"],
    "Age": [],
    "Money": ["$20"]
  },
  "task_type": "reply_email",
  "question": "...",
  "answer": "...",
  "privacy_types": {
    "attribute_sensitive": ["Name", "Credit Card Number"],
    "magnitude_sensitive": ["Age", "Money"]
  },
  "generation_model": "Llama-3.2-1B-Instruct"
}
```

## 注意

1B 模型可以跑通 MVP，但 JSON 偶尔会失败。脚本内置了 JSON 修复与失败跳过机制。正式实验如果质量不足，可以换 3B/8B/API 模型，只需要改 `--model_path` 或替换 `llm_generator.py` 中的调用方式。
