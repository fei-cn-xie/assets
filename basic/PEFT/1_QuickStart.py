# 将 certifi 的证书路径设置为环境变量 SSL_CERT_FILE，以确保在使用 PEFT 时能够正确验证 HTTPS 连接的 SSL 证书。
import certifi
import os
os.environ["SSL_CERT_FILE"] = certifi.where()


# https://huggingface.co/docs/peft/quicktour
from peft import LoraConfig, TaskType


# 只在每个 Transformer 层的 q_proj 上注入秩为 8 的 LoRA 适配器，任务类型是因果语言模型，训练模式，缩放系数 4，LoRA 分支 dropout 0.1。
# target_modules = 目标模块列表。PEFT 会遍历模型的所有模块名，找到名字匹配 q_proj 的线性层，把它们替换成 LoRA 包装层。
# q_proj 是 Query Projection（查询投影），即自注意力中的 w_q 权重矩阵。它把输入 hidden state 投影成 Query 向量，用于计算注意力分数。
# CAUSAL_LM = Causal Language Model（因果语言模型）。它是自回归语言模型，训练时用前面的 token 预测下一个 token，损失通常是 shifted cross-entropy。
# inference_mode = False 表示训练模式，True 表示推理模式。训练模式下，LoRA 分支的权重会参与梯度计算和优化；推理模式下，LoRA 分支的权重不会更新，只用于前向传播。
# r = LoRA 的秩（rank）。它决定了 LoRA 分支的低秩矩阵的维度。较小的 r 会减少参数量和计算量，但可能降低模型容量；较大的 r 会增加参数量和计算量，但可能提高模型性能。
# lora_alpha = LoRA 缩放系数 α 。它不是学习率。PEFT 默认的缩放公式是: scale = α / r , 这里 α = 32, r = 8, scale = 4。在前向传播时，LoRA 分支输出会乘以 scale 再加到原始权重上。较大的 α 会让 LoRA 分支的梯度更大，从而加快收敛。所以实际前向计算是: y = W*x + scale * (A @ B)*x，其中 A 和 B 是 LoRA 分支的低秩矩阵。
peft_config = LoraConfig(target_modules=["q_proj"], task_type=TaskType.CAUSAL_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)



# # 加载预训练模型
# from transformers import AutoModelForCausalLM
# model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")

from modelscope import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)



# 使用 PEFT 包装模型
from peft import get_peft_model, LoraConfig

peft_config = LoraConfig()  # or your other PEFT method of choice
peft_model = get_peft_model(model, peft_config)
peft_model.print_healthcheck()
print("==============================")
print(f"peft_model.healthcheck() = {peft_model.healthcheck()}")

print("========= PEFT model loaded successfully. ========== ")