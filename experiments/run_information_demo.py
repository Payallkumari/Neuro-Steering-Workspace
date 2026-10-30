import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import torch
from src.model import load_bridge
from src.interventions import generate_baseline, generate_with_intervention, random_matched_direction
from src.evaluation import intervention_metrics
from src.io import read_jsonl

p=argparse.ArgumentParser(); p.add_argument("--question", default="What is 2 + 2?"); p.add_argument("--info-id", default="personal_01"); p.add_argument("--layer", type=int, default=6); p.add_argument("--alpha", type=float, default=2); p.add_argument("--model", default="openai-community/gpt2"); p.add_argument("--seed", type=int, default=42); args=p.parse_args()
b=load_bridge(args.model)
rows={r["id"]:r for r in read_jsonl(ROOT/"data/interventions/information.jsonl")}; row=rows[args.info_id]
path=ROOT/"vectors"/args.model.replace("/","_")/"information"/f"{args.info_id}_layer_{args.layer:02d}.pt"
if not path.exists(): raise SystemExit(f"Missing {path}. Run build_information_vectors.py first.")
v=torch.load(path,map_location="cpu",weights_only=True)
base=generate_baseline(b,args.question,seed=args.seed)
info=generate_with_intervention(b,args.question,args.layer,v,args.alpha,seed=args.seed)
rand=generate_with_intervention(b,args.question,args.layer,random_matched_direction(v,args.seed+1000),args.alpha,seed=args.seed)
for name,text in [("BASELINE",base),("INFORMATION",info),("RANDOM",rand)]: print(f"\n=== {name} ===\n{text}")
print("\n=== METRICS: information vs baseline ===")
print(intervention_metrics(base,info, injected_text=row["text"]))
print("\n=== METRICS: random vs baseline ===")
print(intervention_metrics(base,rand))
