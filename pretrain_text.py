import torch
import sys
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from model.model_minimind import MiniMindConfig
from trainer.trainer_utils import init_model

lm_config = MiniMindConfig(hidden_size=768)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model_dir = os.path.join(base_dir, "model")
out_dir = os.path.join(base_dir, "out")

# 加载预训练权重
model, tokenizer = init_model(
    lm_config, from_weight='pretrain', 
    tokenizer_path=model_dir, save_dir=out_dir, device=device
)

# 预训练直接给半句话，让它接龙
prompt_text = "人工智能是"
print(f"\n输入: {prompt_text}")
print("模型续写: ", end="")

inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model.generate(
        **inputs, 
        max_new_tokens=50, 
        do_sample=True, 
        top_p=0.9, 
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        repetition_penalty=1.2  # 防止无限复读
    )

response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(response)