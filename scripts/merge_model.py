import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
ADAPTER_PATH = "./models/adapters/qwen3-finance-v1-final"
MERGED_PATH = "./models/merged/Qwen3-0.6B-Finance-V1"

# 步骤 1: 加载基座模型（fp16，不量化）
print("Loading base model in fp16...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="cpu",          # 合并在 CPU 上做，避免显存不足
    trust_remote_code=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

# 步骤 2: 加载 LoRA 适配器
print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

# 步骤 3: 合并权重
print("Merging weights...")
model = model.merge_and_unload()

# 步骤 4: 保存合并后的完整模型
print(f"Saving merged model to {MERGED_PATH}...")
model.save_pretrained(MERGED_PATH, safe_serialization=True)  # safetensors 格式
tokenizer.save_pretrained(MERGED_PATH)

print("模型合并完成！")
print(f"合并后模型大小: ~1.2GB (fp16)")