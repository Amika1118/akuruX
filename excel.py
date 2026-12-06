import math
from numbers import Real
from pathlib import Path
import pandas as pd, openpyxl
from validation import validate_payload

SHEET="මාසික අමු ආහාර ලැබිම්"
HEADER_ROW=5; FIRST_ROW=6; LAST_ROW=36; DAY_COL=1

def to_review_df(payload):
    validate_payload(payload)
    rows=[]
    for rec in payload["records"]:
        for heading,value in rec.get("values",{}).items():
            rows.append({"day":rec.get("day"),"header":heading,"value":value,"decision":"REVIEW"})
    return pd.DataFrame(rows,columns=["day","header","value","decision"])

def export_approved(template_path,review_df,output_path):
    wb=openpyxl.load_workbook(template_path)
    if SHEET not in wb.sheetnames: raise KeyError(f"Missing sheet: {SHEET}")
    ws=wb[SHEET]
    headers={str(ws.cell(HEADER_ROW,c).value).strip():c for c in range(2,ws.max_column+1)
             if ws.cell(HEADER_ROW,c).value is not None}
    days={ws.cell(r,DAY_COL).value:r for r in range(FIRST_ROW,LAST_ROW+1)
          if isinstance(ws.cell(r,DAY_COL).value,int)}
    written=[]
    for _,item in review_df[review_df.decision.astype(str).str.upper()=="APPROVE"].iterrows():
        if isinstance(item.day,bool) or not isinstance(item.day,Real) or not float(item.day).is_integer():
            raise ValueError(f"Day must be an integer from 1 to 31: {item.day!r}")
        day=int(item.day); heading=str(item.header).strip(); value=item.value
        if day not in days: raise ValueError(f"Day not in template: {day}")
        if heading not in headers: raise KeyError(f"Unknown Excel heading: {heading}")
        if pd.isna(value): continue
        try:
            finite_value = isinstance(value, Real) and math.isfinite(value)
        except OverflowError:
            finite_value = False
        if isinstance(value,bool) or not finite_value:
            raise TypeError(value)
        cell=ws.cell(days[day],headers[heading])
        if isinstance(cell.value,str) and cell.value.startswith("="): raise ValueError(f"Formula protected: {cell.coordinate}")
        cell.value=int(value) if isinstance(value,int) else float(value); written.append(cell.coordinate)
    Path(output_path).parent.mkdir(parents=True,exist_ok=True); wb.save(output_path)
    return written
