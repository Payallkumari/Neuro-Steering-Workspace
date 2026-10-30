import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.model import load_bridge
from src.interventions import generate_baseline, generate_with_intervention
from src.activation import capture_pooled
from src.interventions import contrastive_direction
from src.io import read_jsonl

p=argparse.ArgumentParser(); p.add_argument("--prompt",required=True); p.add_argument("--layer",type=int,default=6); p.add_argument("--alpha",type=float,default=2); args=p.parse_args()
b=load_bridge(); rows=read_jsonl(ROOT/"data/interventions/information.jsonl")
# Kept as a behavioral steering smoke test using the same contrastive machinery.
positive=capture_pooled(b,"Could you please help me with this?",args.layer)
negative=capture_pooled(b,"Help me with this.",args.layer)
v=contrastive_direction(positive,negative)
print("BASELINE:\n",generate_baseline(b,args.prompt))
print("STEERED:\n",generate_with_intervention(b,args.prompt,args.layer,v,args.alpha))
