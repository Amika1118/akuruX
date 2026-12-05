import json
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from datasets import Dataset

def read_annotations(csv_path):
    csv_path=Path(csv_path); df=pd.read_csv(csv_path,encoding="utf-8-sig")
    needed={"image_path","target_json"}
    if not needed.issubset(df.columns): raise ValueError(f"CSV needs {needed}")
    rows=[]
    for i,r in df.iterrows():
        p=Path(str(r.image_path)); p=p if p.is_absolute() else csv_path.parent/p
        if not p.exists(): raise FileNotFoundError(p)
        target=json.loads(r.target_json)
        if not isinstance(target,dict) or not isinstance(target.get("records"),list):
            raise ValueError(f"Bad JSON schema on row {i}")
        with Image.open(p) as im: im.verify()
        rows.append({"image_path":str(p),"target_json":json.dumps(target,ensure_ascii=False),
                     "group_id":str(r.group_id) if "group_id" in df.columns else str(i)})
    if len(rows)<8: raise ValueError("At least 8 labelled examples are needed for a pipeline smoke test.")
    if len(rows)<50: print("WARNING: small dataset; this is only an experiment.")
    return rows

def split_rows(rows,seed=42):
    groups=[r["group_id"] for r in rows]
    if len(set(groups))>1:
        tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed).split(rows,groups=groups))
        return [rows[i] for i in tr],[rows[i] for i in va]
    return train_test_split(rows,test_size=.15,random_state=seed)

def make_dataset(rows,system_prompt,user_prompt):
    items=[]
    for r in rows:
        with Image.open(r["image_path"]) as im: image=ImageOps.exif_transpose(im).convert("RGB").copy()
        items.append({"messages":[
          {"role":"user","content":[{"type":"image","image":image},{"type":"text","text":system_prompt+"\\n"+user_prompt}]},
          {"role":"assistant","content":[{"type":"text","text":r["target_json"]}]}
        ]})
    return Dataset.from_list(items)
