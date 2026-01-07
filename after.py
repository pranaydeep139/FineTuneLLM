import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_id = "Qwen/Qwen2.5-7B-Instruct"
lora_path = "qwen7b-lora"

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    base_id,
    device_map="mps",
    torch_dtype=torch.float16,
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(model, lora_path)

prompt = "Explain money laundering"

inputs = tokenizer(prompt, return_tensors="pt").to("mps")

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=150)

print(tokenizer.decode(output[0], skip_special_tokens=True))
