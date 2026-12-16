"""WordNet 补全尝试 2：用上下文表示（layer 3 残差流）训练语义类分类器（WSD）。

- 样本：语料中「整词 + WordNet 有类」的 token 位置；特征=layer L 残差向量(512d)；标签=lexname
- 按 token id 划分 train/held-out（测对未见词的泛化）
- 若 held-out 准确率足够（top1 >= 0.45），则用它给 v3 中 unlabeled 整词补标签
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/pythia-70m-deduped"
SAE_DIR = "F:/models/sae_pythia70m_L3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_tokens", type=int, default=60000)
    ap.add_argument("--text", default="F:/fmf-data/text/en-50mb.txt")
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn as nn
    from sae_lens.load_model import load_model

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_v2.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    n_classes = len(lexname_to_id)
    cfg = json.loads((Path(SAE_DIR) / "cfg.json").read_text(encoding="utf-8"))
    hook = cfg["hook_name"]

    model = load_model("TransformerBridge", MODEL_DIR, device="cpu")
    tok = model.tokenizer
    ids = []
    with open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) >= args.n_tokens + model.cfg.n_ctx:
                break

    feats, labels, tids = [], [], []
    ctx = model.cfg.n_ctx
    for start in range(0, min(len(ids), args.n_tokens), ctx):
        seg = ids[start:start + ctx]
        if len(seg) < 2:
            break
        with torch.no_grad():
            _, cache = model.run_with_cache(torch.tensor([seg]))
            resid = cache[hook][0].float().numpy()  # (T,512)
        for j, tid in enumerate(seg):
            c = token_to_lex.get(int(tid), 0)
            if c != 0:
                feats.append(resid[j]); labels.append(c); tids.append(int(tid))
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    tids = np.asarray(tids, dtype=np.int64)
    print(f"collected {len(labels)} occurrences, {len(set(tids.tolist()))} unique tokens", flush=True)

    # split by token id
    uniq = np.unique(tids)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(uniq))
    n_tr = int(0.8 * len(uniq))
    tr_ids = set(uniq[perm[:n_tr]].tolist()); va_ids = set(uniq[perm[n_tr:]].tolist())
    tr = np.array([t in tr_ids for t in tids]); va = ~tr
    Xtr = torch.tensor(feats[tr]); ytr = torch.tensor(labels[tr])
    Xva = torch.tensor(feats[va]); yva = torch.tensor(labels[va])
    print(f"train occ={tr.sum()} val occ={va.sum()}", flush=True)

    clf = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, n_classes))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    for ep in range(25):
        opt.zero_grad(); loss = lossf(clf(Xtr), ytr); loss.backward(); opt.step()
    with torch.no_grad():
        lg = clf(Xva)
        top1 = (lg.argmax(1) == yva).float().mean().item()
        top5 = (lg.topk(5, dim=1).indices == yva.unsqueeze(1)).any(1).float().mean().item()
    print(f"CONTEXT-Classifer held-out top1={top1:.3f} top5={top5:.3f}", flush=True)

    res = {"n_occ": int(len(labels)), "n_unique": int(len(uniq)),
           "heldout_top1": float(top1), "heldout_top5": float(top5)}
    (ROOT / "artifacts" / "wsd_probe.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
