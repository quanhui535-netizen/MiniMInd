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

# 加载 DPO 权重
model, tokenizer = init_model(
    lm_config, from_weight='dpo', 
    tokenizer_path=model_dir, save_dir=out_dir, device=device
)

# 同样的对话模板和问题，方便和 SFT 对比
messages = [{"role": "user", "content": "你好，请介绍一下你自己。"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print(f"\n用户提问: {messages[0]['content']}")
print("模型回答: ", end="")

inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model.generate(
        **inputs, 
        max_new_tokens=80, 
        do_sample=True, 
        top_p=0.9, 
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        repetition_penalty=1.2
    )

response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(response)