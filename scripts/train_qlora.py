import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 用于训练的基模型
MODEL_NAME = "Qwen/Qwen2.5-0.5B"

# ========== 1. 4-bit 量化加载基座（阶段2） ==========

# 4-bit 量化配置 - QLoRA的标准做法
bnb_config = BitsAndBytesConfig(
    load_in_4bit= True,
    bnb_4bit_quant_type="nf4", # 专为正态分布权重设计的量化类型
    bnb_4bit_compute_dtype=torch.float16, # 计算精度:fp16平衡速度与精度
    bnb_4bit_use_double_quant=True # 双重量化:更节节省显存
)


# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=MODEL_NAME, 
    trust_remote_code=True
    )

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token # Qwen3 默认无pad_token

# 加载量化模型
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",                # PyTorch 原生注意力，免编译开箱即用（WSL2 推荐）
    # attn_implementation="flash_attention_2",  # 备选：需在 WSL2 内编译 flash-attn（装 cuda-toolkit + ninja）
)

# 准备 k-bit 训练
model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()  # 梯度检查点：用计算换显存

print(f"模型加载完成，显存占用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")


# ========== 2. LoRA 配置 ==========

from peft import LoraConfig

lora_config = LoraConfig(
    r=16,                                    # 秩：控制适配器容量，16 是性价比之选
    lora_alpha=32,                             # 缩放因子，通常为 r 的 2 倍
    target_modules=[                           # 注入 LoRA 的模块
        "q_proj", "k_proj", "v_proj", "o_proj",   # attention 四件套
        "gate_proj", "up_proj", "down_proj",    # FFN 三件套
    ],
    lora_dropout=0.05,                          # dropout 防过拟合
    bias="none",                               # 不训练 bias
    task_type="CAUSAL_LM",                      # 因果语言模型任务
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出示例：trainable params: 9,175,040 || all params: 608,175,040 || trainable%: 1.5088%