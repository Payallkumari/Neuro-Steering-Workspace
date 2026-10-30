import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.model import load_bridge
from src.activation import inspect_hooks

p=argparse.ArgumentParser(); p.add_argument("--model", default="openai-community/gpt2"); p.add_argument("--layer", type=int, default=None); args=p.parse_args()
b=load_bridge(args.model)
print("n_layers:", b.bridge.cfg.n_layers, "d_model:", b.bridge.cfg.d_model)
for name in inspect_hooks(b, args.layer): print(name)
