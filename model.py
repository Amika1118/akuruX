import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
from peft import LoraConfig
from config import *

def supports_native_bf16():
    """Return True only on Ampere+ CUDA devices (compute capability >= 8.0)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0)

def compute_dtype():
    return torch.bfloat16 if supports_native_bf16() else torch.float16

def processor():
    return AutoProcessor.from_pretrained(MODEL_ID,min_pixels=MIN_PIXELS,max_pixels=MAX_PIXELS)

def quant_config():
    if not torch.cuda.is_available(): raise RuntimeError("Enable a Colab GPU runtime.")
    return BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=compute_dtype())

def lora_config():
    return LoraConfig(r=LORA_R,lora_alpha=LORA_ALPHA,lora_dropout=LORA_DROPOUT,
        bias="none",task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])

def load_base():
    return Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,torch_dtype=compute_dtype(),device_map="auto",
        quantization_config=quant_config(),attn_implementation="sdpa")
