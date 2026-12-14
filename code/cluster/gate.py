import json
import sys


def bpb(v):
    return json.load(open(f"runs/{v}_s0/metrics.json"))["val_bpb"]


bpe, tree, rand = bpb("bpe"), bpb("tree"), bpb("random")
h1_fail = (tree - bpe) > 0.05      # H1: tree 不得比 BPE 差超过 0.05
h4_fail = (rand - tree) <= 0.05    # H4: random 必须显著比 tree 差
print(f"bpe={bpe:.4f} tree={tree:.4f} random={rand:.4f} "
      f"h1_fail={h1_fail} h4_fail={h4_fail}")
sys.exit(1 if (h1_fail or h4_fail) else 0)
