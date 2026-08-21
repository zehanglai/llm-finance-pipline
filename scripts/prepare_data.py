import re
import json
import random

def clean_text(text:str) -> str:
    """清洗文本：去除多余空白、特殊字符、HTML 标签"""
    text:str = re.sub(r"<[^>]+>", "", text)          # 去 HTML
    text:str = re.sub(r"\s+", " ", text).strip()      # 合并空白
    text:str = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)  # 去控制字符
    return text

def validate_sample(sample: dict) -> bool:
    """校验单条数据质量"""
    if not sample.get("instruction") or not sample.get("output"):
        return False
    if len(sample["instruction"]) < 10 or len(sample["output"]) < 20:
        return False
    if len(sample["instruction"]) > 1024 or len(sample["output"]) > 2048:
        return False
    return True

def process_data(input_path: str, output_path: str):
    with open(input_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 清洗 + 校验
    cleaned = []
    for sample in raw_data:
        sample["instruction"] = clean_text(sample["instruction"])
        sample["input"] = clean_text(sample.get("input", ""))
        sample["output"] = clean_text(sample["output"])
        if validate_sample(sample):
            cleaned.append(sample)

    # 去重（基于 instruction 哈希）
    seen = set()
    deduped = []
    for s in cleaned:
        h = hash(s["instruction"])
        if h not in seen:
            seen.add(h)
            deduped.append(s)

    # 打乱并切分 train/val (95/5)
    random.shuffle(deduped)
    split_idx = int(len(deduped) * 0.95)
    train_data = deduped[:split_idx]
    val_data = deduped[split_idx:]

    print(f"原始: {len(raw_data)} → 清洗后: {len(cleaned)} → 去重后: {len(deduped)}")
    print(f"训练集: {len(train_data)} | 验证集: {len(val_data)}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"train": train_data, "val": val_data}, f, ensure_ascii=False, indent=2)

process_data("data/raw/finance_qa.json","data/processed/finance_qa_clean.json")