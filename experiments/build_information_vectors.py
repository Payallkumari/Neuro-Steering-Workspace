import argparse, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import torch
from src.model import load_bridge
from src.activation import capture_pooled
from src.interventions import contrastive_direction
from src.io import read_jsonl

p=argparse.ArgumentParser(); p.add_argument("--layer", type=int, default=6); p.add_argument("--pooling", default="last"); p.add_argument("--model", default="openai-community/gpt2"); args=p.parse_args()
b=load_bridge(args.model)
rows=read_jsonl(ROOT/"data/interventions/information.jsonl")
out=ROOT/"vectors"/args.model.replace("/","_")/"information"; out.mkdir(parents=True,exist_ok=True)
for row in rows:
    pos=capture_pooled(b,row["text"],args.layer,args.pooling)
    ctl=capture_pooled(b,row["neutral_text"],args.layer,args.pooling)
    v=contrastive_direction(pos,ctl)
    torch.save(v,out/f"{row['id']}_layer_{args.layer:02d}.pt")
    meta={"model_id":args.model,"layer":args.layer,"hook_name":f"blocks.{args.layer}.hook_out","pooling":args.pooling,"kind":"contrastive_information_direction","source_id":row["id"],"category":row["category"],"d_model":int(b.bridge.cfg.d_model)}
    (out/f"{row['id']}_layer_{args.layer:02d}.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("saved", row["id"])
