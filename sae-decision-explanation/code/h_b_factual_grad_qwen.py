"""H-B（Qwen3-1.7B）梯度归因版：正确 vs 错误事实问答的语义类级归因。

- 事实题 91 条（同 h_b_factual_qwen.py）
- 归因：梯度 × 输入 embedding 的 L2 范数（每 token），聚合到语义类（+ PROPER 专名类）
- 指标：正确 vs 错误的类分布 JS、5 折 CV logistic AUC
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/qwen3-1.7b"


def main():
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS, ELEMENTS

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    C0 = len(lexname_to_id)
    PROPER = C0
    C = C0 + 1
    id_to_lex[PROPER] = "PROPER"

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    emb_layer = model.get_input_embeddings()

    prompts = [(f"The capital of {c} is", cap) for c, cap in CAPITALS] + \
              [(f"The chemical symbol for {e} is", s) for e, s in ELEMENTS]

    recs = []
    for prompt, expected in prompts:
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        inp = ids.unsqueeze(0).to("cuda")
        with torch.no_grad():
            base_logits = model(input_ids=inp).logits[0, -1].float()
            pred = int(base_logits.argmax())
        exp_ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
        exp_first = int(exp_ids[0]) if exp_ids else -1
        correct = (pred == exp_first)

        emb = emb_layer(inp).detach().requires_grad_(True)
        out = model(inputs_embeds=emb)
        logit = out.logits[0, -1, pred]
        grad = torch.autograd.grad(logit, emb)[0][0].float()  # (T,2048)
        score = grad.norm(dim=-1).detach().cpu().numpy()       # (T,)

        seg = ids.tolist()
        cls = []
        for t in seg:
            c = token_to_lex.get(int(t), 0)
            s = tok.decode([int(t)]).strip()
            if c == 0 and len(s) >= 2 and s.isalpha() and s[:1].isupper():
                c = PROPER
            cls.append(c)
        cls = np.array(cls)
        d = np.zeros(C)
        for i in range(len(seg)):
            if cls[i] != 0:
                d[cls[i]] += score[i]
        d = d / d.sum() if d.sum() > 0 else np.eye(1, C, 1).ravel()
        recs.append({"correct": bool(correct), "dist": d.tolist()})

    y = np.array([1 if r["correct"] else 0 for r in recs])
    n_c = int(y.sum()); n_w = len(y) - n_c
    D = np.array([r["dist"] for r in recs], dtype=np.float64)
    p1 = D[y == 1].mean(0); p0 = D[y == 0].mean(0)
    eps = 1e-12
    js = 0.5 * (np.sum(p1 * np.log((p1 + eps) / (0.5 * (p1 + p0) + eps))) +
                np.sum(p0 * np.log((p0 + eps) / (0.5 * (p1 + p0) + eps))))
    diff = p1 - p0
    order = np.argsort(-np.abs(diff))[:10]
    topdiff = [{"class": id_to_lex.get(int(i), str(i)), "correct": float(p1[i]),
                "wrong": float(p0[i]), "diff": float(diff[i])} for i in order]

    # CV AUC
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y)); folds = np.array_split(idx, 5); aucs = []
    for k in range(5):
        va = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            continue
        Xtr = torch.tensor(D[tr].astype(np.float32)); ytr = torch.tensor(y[tr], dtype=torch.float32)
        Xva = torch.tensor(D[va].astype(np.float32))
        w = torch.zeros(C, requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr)
            loss.backward(); opt.step()
        with torch.no_grad():
            s = (Xva @ w + b).numpy()
        pos = s[y[va] == 1]; neg = s[y[va] == 0]
        if len(pos) and len(neg):
            aucs.append(float((pos[:, None] > neg[None, :]).mean()))
    auc = float(np.mean(aucs)) if aucs else float("nan")

    out = {"n": len(recs), "n_correct": n_c, "n_wrong": n_w, "js": float(js),
           "auc": auc, "top_class_diff": topdiff}
    (ROOT / "artifacts" / "h_b_factual_grad_qwen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
