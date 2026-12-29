import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from peft import AutoPeftModel

peft_model = AutoPeftModel.from_pretrained("smangrul/openai-whisper-large-v2-LORA-colab")
print(f"peft adapter is : {peft_model.get_peft_model()}")
