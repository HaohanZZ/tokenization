"""H-B：正确 vs 错误（幻觉代理）决策的语义类级注意力归因。

- 样本：从 held-out 文本采样前缀（长度 L=32），实际下一 token 为 ground truth；
- 正确 = 模型 top-1 == 实际下一 token；错误 = top-1 != 实际（幻觉/预测错误代理）；
- 归因：最后一位置的注意力（各层各头平均）→ 聚合到语义类（v3，47 类含 FUNC；NONE 排除后归一）；
- 比较正确/错误两组的类分布：JS 散度、逐类差异、熵；并用类分布特征训练线性分类器做 5 折 CV（AUC）。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/pythia-70m-deduped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="F:/fmf-data/text/en-50mb.txt")
    ap.add_argument("--n_samples", type=int, default=400)
    ap.add_argument("--prefix_len", type=int, default=32)
    ap.add_argument("--stride", type=int, default=200)
    args = ap.parse_args()

    import numpy as np
    import torch
    from sae_lens.load_model import load_model

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_v3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    C = len(lexname_to_id)

    model = load_model("TransformerBridge", MODEL_DIR, device="cpu")
    tok = model.tokenizer

    print("tokenizing corpus ...", flush=True)
    ids = []
    with open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) > args.n_samples * args.stride + args.prefix_len + 10:
                break
    ids = np.asarray(ids, dtype=np.int64)
    print("corpus tokens:", len(ids), flush=True)

    n_layers = model.cfg.n_layers
    L = args.prefix_len
    recs = []
    pos = 0
    tried = 0
    while len(recs) < args.n_samples and pos + L + 1 < len(ids):
        seg = ids[pos:pos + L]
        target = int(ids[pos + L])
        pos += args.stride
        tried += 1
        x = torch.tensor(np.array([seg], dtype=np.int64))
        with torch.no_grad():
            logits, cache = model.run_with_cache(x)
            pred = int(logits[0, -1].argmax())
            # 注意力：各层各头平均，最后 query 位置 -> 输入位置
            attn = None
            for l in range(n_layers):
                p = cache[f"blocks.{l}.attn.hook_pattern"][0, :, -1, :].float().mean(0).numpy()
                attn = p if attn is None else attn + p
            attn = attn / n_layers
        # 聚合到语义类
        cls = np.array([token_to_lex.get(int(t), 0) for t in seg], dtype=np.int64)
        cd = np.zeros(C, dtype=np.float64)
        for i in range(L):
            if cls[i] != 0:
                cd[cls[i]] += attn[i]
        if cd.sum() > 0:
            cd = cd / cd.sum()
        else:
            cd = np.zeros(C)
            cd[1] = 1.0  # 无非空类时占位（FUNC）
        recs.append({"correct": bool(pred == target), "class_dist": cd.tolist(),
                     "pred": pred, "target": target})

    n_correct = sum(r["correct"] for r in recs)
    n_wrong = len(recs) - n_correct
    print(f"samples={len(recs)} correct={n_correct} wrong={n_wrong}", flush=True)

    D = np.array([r["class_dist"] for r in recs], dtype=np.float64)
    y = np.array([1 if r["correct"] else 0 for r in recs], dtype=np.int64)
    if n_correct == 0 or n_wrong == 0:
        print("警告：样本组为空，无法比较"); return

    p1 = D[y == 1].mean(0); p0 = D[y == 0].mean(0)
    eps = 1e-12
    js = 0.5 * (np.sum(p1 * np.log((p1 + eps) / (0.5 * (p1 + p0) + eps))) +
                np.sum(p0 * np.log((p0 + eps) / (0.5 * (p1 + p0) + eps))))
    # 逐类差异（均值差）
    diff = p1 - p0
    order = np.argsort(-np.abs(diff))
    per_class = [{"class": id_to_lex.get(int(c), str(c)), "correct": float(p1[c]),
                  "wrong": float(p0[c]), "diff": float(diff[c])} for c in order[:12]]

    # 熵
    ent1 = float(-(p1 * np.log(p1 + eps)).sum())
    ent0 = float(-(p0 * np.log(p0 + eps)).sum())

    # 线性分类器 5 折 CV（class_dist -> correct）
    from numpy.random import default_rng
    rng = default_rng(0)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    aucs = []
    for k in range(5):
        va = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
        Xtr = D[tr].astype(np.float32); ytr = y[tr]; Xva = D[va].astype(np.float32); yva = y[va]
        # 简单 logistic regression (torch)
        w = torch.zeros(C, requires_grad=True); b = torch.zeros(1, requires_grad=True)
        Xt = torch.tensor(Xtr); yt = torch.tensor(ytr, dtype=torch.float32)
        opt = torch.optim.Adam([w, b], lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            logit = Xt @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt)
            loss.backward(); opt.step()
        with torch.no_grad():
            score = torch.tensor(Xva, dtype=torch.float32) @ w + b
            # AUC
            from itertools import product
            pos_s = score[yva == 1]; neg_s = score[yva == 0]
            if len(pos_s) and len(neg_s):
                pair = (pos_s[:, None] > neg_s[None, :]).float()
                aucs.append(float(pair.mean().item()))
    auc = float(np.mean(aucs)) if aucs else float("nan")

    out = {
        "n_samples": len(recs), "n_correct": int(n_correct), "n_wrong": int(n_wrong),
        "js_divergence": float(js),
        "entropy_correct": ent1, "entropy_wrong": ent0,
        "top_class_diff": per_class,
        "cv_auc_class_dist_to_correct": auc,
        "n_classes": C,
    }
    (ROOT / "artifacts" / "h_b_attribution.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2)[:3000])
    print("saved artifacts/h_b_attribution.json")


if __name__ == "__main__":
    main()
