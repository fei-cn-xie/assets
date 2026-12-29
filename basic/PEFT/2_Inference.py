import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
import torch

device = torch.accelerator.current_accelerator()

peft_model = AutoPeftModelForCausalLM.from_pretrained("ybelkada/opt-350m-lora")

tokenizer = AutoTokenizer.from_pretrained("facebook/opt-350m")
# tokenizer = AutoTokenizer.from_pretrained("facebook/opt-350m")
# from modelscope import AutoModel
# repo_id = "openmoss/MOSS-Audio-Tokenizer-Nano"
# tokenizer = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()

# tokenizer.peft_model(
# print(f"peft adapter is : {peft_model.get_peft_model()}")

peft_model = peft_model.to(device)
peft_model.eval()
inputs = tokenizer("What are we having for dinner?", return_tensors="pt")

print("========= PEFT Inference ========== ")
outputs = peft_model.generate(input_ids=inputs["input_ids"].to(peft_model.device), do_sample=True, temperature=0.7)
print(tokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)[0])

