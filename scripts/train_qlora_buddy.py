"""
Qwen3-0.6B-Base 金融领域 QLoRA 微调训练脚本（修正版 v2）
======================================================
修正说明（相对原文档）：
  1. 移除 formatting_func —— TRL 0.15 已删除该参数，传入即 TypeError
  2. 显式指定 dataset_text_field="text"
  3. 补上 eval_dataset —— 原文档 eval_strategy="epoch" 却没传验证集，
     训练完第一个 epoch 必报错
  4. train/val 分开加载（load_dataset 的 field 参数只能取一个顶层键）
  5. 显存预期峰值 ~2.5-3GB（RTX 4060 8GB 宽裕）

运行方式（在 WSL2 项目根目录）:
  uv run python scripts/train_qlora.py

监控:
  另开终端: uv run tensorboard --logdir ./models/adapters/qwen3-finance-v1 --port 6006
           nvidia-smi -l 5
"""
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"   # 或本地路径 models/base/Qwen3-0.6B-Base
DATA_PATH = "data/processed/finance_qa_clean.json"
OUTPUT_DIR = "./models/adapters/qwen3-finance-v1"

# ========== 1. 4-bit 量化加载基座（阶段2） ==========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NF4 量化
    bnb_4bit_compute_dtype=torch.bfloat16, # 计算精度 bf16（Qwen3 原生 bf16，避免 fp16/bf16 混用报错）
    bnb_4bit_use_double_quant=True,       # 双重量化
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # Qwen3 默认无 pad_token
print("chat_template 存在:", tokenizer.chat_template is not None)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",           # PyTorch 原生注意力，免编译（4060 直接跑）
)

model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()
print(f"模型加载完成，显存占用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# ========== 2. LoRA 配置 ==========
lora_config = LoraConfig(
    r=16,                                 # 秩
    lora_alpha=32,                        # 2×r
    target_modules=[                      # attention 四件套 + FFN 三件套
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()        # 预期 trainable% ≈ 1.5%

# ========== 3. 数据格式化（ChatML 模板） ==========
ALPACA_PROMPT = """<|im_start|>system
你是一位专业的金融领域AI助手，请准确、专业地回答用户的金融相关问题。<|im_end|>
<|im_start|>user
{instruction}
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""


def format_instruction(sample):
    prompt = ALPACA_PROMPT.format(
        instruction=sample["instruction"],
        input=f"背景信息：{sample.get('input', '')}\n" if sample.get("input") else "",
        output=sample["output"],
    )
    return {"text": prompt}


# train / val 分别加载（field 一次只能取一个顶层键）
train_ds = load_dataset("json", data_files=DATA_PATH, field="train", split="train")
val_ds = load_dataset("json", data_files=DATA_PATH, field="val", split="train")

train_ds = train_ds.map(format_instruction, remove_columns=train_ds.column_names)
val_ds = val_ds.map(format_instruction, remove_columns=val_ds.column_names)

print(f"训练样本: {len(train_ds)} | 验证样本: {len(val_ds)}")
print("样本示例:\n", train_ds[0]["text"][:300], "...")

# ========== 4. 训练配置 ==========
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,        # 等效 batch=8
    max_length=2048,                       # TRL 1.x: max_seq_length 已更名 max_length
    dataset_text_field="text",            # 修正：显式指定文本列
    learning_rate=2e-4,
    warmup_steps=5,                        # TRL 1.x: warmup_ratio 不存在，改用 warmup_steps
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,                            # 混合精度（Qwen3 原生 bf16，4060 支持）
    gradient_checkpointing=True,          # 用计算换显存
    optim="adamw_8bit",                   # 8-bit 优化器省显存
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=3,
    eval_strategy="epoch",                # 修正：现在有 eval_dataset 了
    report_to="tensorboard",
    seed=42,
    dataloader_num_workers=2,
    remove_unused_columns=False,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,                  # 修正：补上验证集
    processing_class=tokenizer,           # TRL 0.15 写法（tokenizer 参数已移除）
)

# ========== 5. 启动训练 ==========
trainer.train()

# 保存 LoRA 适配器
trainer.model.save_pretrained("./models/adapters/qwen3-finance-v1-final")
tokenizer.save_pretrained("./models/adapters/qwen3-finance-v1-final")
print("训练完成！LoRA 适配器已保存。")
