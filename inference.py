import json,re,torch
from peft import PeftModel
from config import *
from model import processor,load_base
from PIL import Image,ImageOps

def load_adapter():
    proc=processor(); model=PeftModel.from_pretrained(load_base(),str(ADAPTER_DIR))
    model.eval(); return model,proc

def predict(image_path,model,proc):
    with Image.open(image_path) as im: image=ImageOps.exif_transpose(im).convert("RGB")
    messages=[{"role":"user","content":[{"type":"image","image":image},
        {"type":"text","text":SYSTEM_PROMPT+"\\n"+USER_PROMPT}]}]
    prompt=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs=proc(text=[prompt],images=[image],return_tensors="pt",padding=True)
    device=next(model.parameters()).device
    inputs={k:v.to(device) if hasattr(v,"to") else v for k,v in inputs.items()}
    with torch.inference_mode(): out=model.generate(**inputs,max_new_tokens=MAX_NEW_TOKENS,do_sample=False)
    return proc.batch_decode(out[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)[0].strip()

def parse_json(text):
    text=re.sub(r"^```(?:json)?\\s*|\\s*```$","",text.strip(),flags=re.I)
    a,b=text.find("{"),text.rfind("}")
    if a<0 or b<=a: raise ValueError("No JSON object in model response.")
    obj=json.loads(text[a:b+1])
    if not isinstance(obj,dict) or not isinstance(obj.get("records"),list):
        raise ValueError("Expected object with records list.")
    return obj
