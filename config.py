import os
from pathlib import Path

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
ROOT = Path(os.environ.get("AKURUX_ROOT", "/content/sinhala_image_to_excel"))
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
ADAPTER_DIR = OUT_DIR / "adapter"
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 512 * 28 * 28
MAX_NEW_TOKENS = 4096
EPOCHS = 2
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 1e-4
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
SYSTEM_PROMPT = ("Extract handwritten Sinhala table data. Return valid JSON only: "
 '{"records":[{"day":1,"values":{"EXACT_SINHALA_HEADING":12.5}}]}. '
 "Use null for blank or unreadable cells. Preserve decimals and exact headings. "
 "Never guess, invent values, or calculate totals.")
USER_PROMPT = "Read the table image and return all visible daily rows as JSON."
for p in (DATA_DIR, OUT_DIR, ADAPTER_DIR): p.mkdir(parents=True,exist_ok=True)
