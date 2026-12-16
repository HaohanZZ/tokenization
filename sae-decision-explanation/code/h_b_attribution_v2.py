"""H-B v2：比较多种归因方法对「正确 vs 错误(next-token)」的语义类区分力。

方法：
- attn_avg: 各层各头平均的 last-query attention
- attn_last: 最后一层 last-query attention
- rollout: 跨层 attention rollout（0.5I+0.5A 均值头）
- grad: 输入 embedding 梯度 L2 范数（HF 模型）
每种方法 → 按语义类聚合 → 5 折 CV logistic AUC。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/pythia-70m-deduped"


def cv_auc(D, y, C, seed=0):
    import numpy as np
    import torch
    from numpy.random import default_rng
    rng = default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    aucs = []
    for k in range(5):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        Xtr = torch.tensor(D[tr].astype(np.float32))
        ytr = torch.tensor(y[tr], dtype=torch.float32)
        Xva = torch.tensor(D[va].astype(np.float32))
        w = torch.zeros(C, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr)
            loss.backward(); opt.step()
        with torch.no_grad():
            score = (Xva @ w + b).numpy()
        pos = score[y[va] == 1]; neg = score[y[va] == 0]
        if len(pos) and len(neg):
            aucs.append(float((pos[:, None] > neg[None, :]).mean()))
    return float(np.mean(aucs)) if aucs else float("nan")


def agg_class(w, cls, C):
    import numpy as np
    d = np.zeros(C, dtype=np.float64)
    for i in range(len(w)):
        if cls[i] != 0:
            d[cls[i]] += w[i]
    s = d.sum()
    if s > 0:
        d /= s
    else:
        d[0] = 1.0
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="F:/fmf-data/text/en-50mb.txt")
    ap.add_argument("--n_samples", type=int, default=300)
    ap.add_argument("--prefix_len", type=int, default=32)
    ap.add_argument("--stride", type=int, default=200)
    args = ap.parse_args()

    import numpy as np
    import torch
    from sae_lens.load_model import load_model
    from transformers import AutoModelForCausalLM

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_v3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    C = len(lexname_to_id)

    model = load_model("TransformerBridge", MODEL_DIR, device="cpu")
    tok = model.tokenizer
    hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

    ids = []
    with open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) > args.n_samples * args.stride + args.prefix_len + 10:
                break
    ids = np.asarray(ids, dtype=np.int64)
    L = args.prefix_len
    n_layers = model.cfg.n_layers

    recs = []
    pos = 0
    while len(recs) < args.n_samples and pos + L + 1 < len(ids):
        seg = ids[pos:pos + L]
        target = int(ids[pos + L])
        pos += args.stride
        x = torch.tensor(np.array([seg], dtype=np.int64))
        with torch.no_grad():
            logits, cache = model.run_with_cache(x)
            pred = int(logits[0, -1].argmax())
            pats = [cache[f"blocks.{l}.attn.hook_pattern"][0].float().mean(0).numpy()
                    for l in range(n_layers)]  # each (L,L)
        attn_avg = np.mean(pats, axis=0)[-1]        # (L,)
        attn_last = pats[-1][-1]                    # (L,)
        # rollout
        R = 0.5 * np.eye(L) + 0.5 * pats[0]
        for l in range(1, n_layers):
            A = 0.5 * np.eye(L) + 0.5 * pats[l]
            R = A @ R
        attn_roll = R[-1]
        # gradient attribution (HF)
        emb = hf.get_input_embeddings()(x)
        emb.requires_grad_(True)
        out = hf(inputs_embeds=emb)
        logits_hf = out.logits[0, -1]
        top = int(logits_hf.argmax())
        g = torch.autograd.grad(logits_hf[top], emb)[0][0]  # (L,512)
        gradw = g.detach().norm(dim=-1).numpy()

        cls = np.array([token_to_lex.get(int(t), 0) for t in seg], dtype=np.int64)
        recs.append({
            "correct": bool(pred == target),
            "dists": {
                "attn_avg": agg_class(attn_avg, cls, C).tolist(),
                "attn_last": agg_class(attn_last, cls, C).tolist(),
                "rollout": agg_class(attn_roll, cls, C).tolist(),
                "grad": agg_class(gradw, cls, C).tolist(),
            },
        })
        if len(recs) % 50 == 0:
            print("processed", len(recs), flush=True)

    n_c = sum(r["correct"] for r in recs)
    y = np.array([1 if r["correct"] else 0 for r in recs], dtype=np.int64)
    print(f"samples={len(recs)} correct={n_c} wrong={len(recs)-n_c}", flush=True)
    out = {"n_samples": len(recs), "n_correct": n_c, "n_wrong": len(recs) - n_c, "methods": {}}
    for m in ["attn_avg", "attn_last", "rollout", "grad"]:
        D = np.array([r["dists"][m] for r in recs], dtype=np.float64)
        p1 = D[y == 1].mean(0); p0 = D[y == 0].mean(0)
        eps = 1e-12
        js = 0.5 * (np.sum(p1 * np.log((p1 + eps) / (0.5 * (p1 + p0) + eps))) +
                    np.sum(p0 * np.log((p0 + eps) / (0.5 * (p1 + p0) + eps))))
        out["methods"][m] = {
            "js": float(js),
            "auc": cv_auc(D, y, C),
            "correct_top_class": float((D[y == 1].mean(1)).mean()),
        }
    (ROOT / "artifacts" / "h_b_attribution_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
