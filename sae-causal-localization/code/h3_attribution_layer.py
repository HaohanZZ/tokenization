"""实验三 P0-3 / P0-4：H-B 层扫描 / v4 语义表重检（梯度归因）。

对 91 道事实 cloze 题（71 首都 + 20 元素符号）：
- 先用 clean 前向得到预测 token（pred），correct = (pred == expected first token)；
- 再用 inputs_embeds 作为 leaf（requires_grad），在 layers 7/14/21 的输出处捕获梯度张量，
  一次 backward 得到各层每个 token 位置的梯度范数作为归因分数（同时得到 embedding 层归因）；
- 按 token 的语义类聚合（+ PROPER 类，口径同实验二 h_b_factual_grad_qwen.py），
  比较 correct vs wrong 的类分布：JS、top class diff、5-fold CV logistic AUC。

用法：
  python h3_attribution_layer.py --lex token_to_lex_qwen3.json --tag v3
  python h3_attribution_layer.py --lex token_to_lex_qwen3_v4.json --tag v4
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
EXP2_CODE = WORKSPACE / "实验二-SAE决策解释" / "code"
EXP2_ART = WORKSPACE / "实验二-SAE决策解释" / "artifacts"
sys.path.insert(0, str(EXP2_CODE))
MODEL_DIR = "F:/models/qwen3-1.7b"
LAYERS = [7, 14, 21]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lex", default="token_to_lex_qwen3.json")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS, ELEMENTS

    lex_path = Path(args.lex)
    if not lex_path.is_absolute():
        lex_path = EXP2_ART / lex_path
    ttl = json.loads(lex_path.read_text(encoding="utf-8"))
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
    for p in model.parameters():
        p.requires_grad_(False)
    emb_layer = model.get_input_embeddings()

    prompts = [(f"The capital of {c} is", cap) for c, cap in CAPITALS] + \
              [(f"The chemical symbol for {e} is", s) for e, s in ELEMENTS]
    stages = ["emb"] + [f"L{L}" for L in LAYERS]
    recs = {s: [] for s in stages}
    y = []

    for qi, (prompt, expected) in enumerate(prompts):
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        inp = ids.unsqueeze(0).to("cuda")
        with torch.no_grad():
            base_logits = model(input_ids=inp).logits[0, -1].float()
            pred = int(base_logits.argmax())
        exp_ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
        exp_first = int(exp_ids[0]) if exp_ids else -1
        correct = (pred == exp_first)
        y.append(1 if correct else 0)

        stored = {}
        hooks = []
        for L in LAYERS:
            layer_mod = model.model.layers[L]

            def make_hook(L):
                def hook(module, inputs, output):
                    t = output[0] if isinstance(output, tuple) else output
                    stored[L] = t
                return hook
            hooks.append(layer_mod.register_forward_hook(make_hook(L)))
        try:
            with torch.enable_grad():
                emb = emb_layer(inp).detach().requires_grad_(True)
                out = model(inputs_embeds=emb)
                logit = out.logits[0, -1, pred].float()
                targets = [emb] + [stored[L] for L in LAYERS]
                grads = torch.autograd.grad(logit, targets, allow_unused=True)
        finally:
            for h in hooks:
                h.remove()

        # token classes
        seg = ids.tolist()
        cls = []
        for t in seg:
            c = token_to_lex.get(int(t), 0)
            s = tok.decode([int(t)]).strip()
            if c == 0 and len(s) >= 2 and s.isalpha() and s[:1].isupper():
                c = PROPER
            cls.append(c)
        cls = np.array(cls)
        grad_map = {"emb": grads[0]} if grads[0] is not None else {}
        for L, g in zip(LAYERS, grads[1:]):
            if g is not None:
                grad_map[f"L{L}"] = g
        for stage in stages:
            g = grad_map.get(stage)
            if g is None:
                d = np.zeros(C)
            else:
                score = g[0].float().norm(dim=-1).detach().cpu().numpy()
                d = np.zeros(C)
                for i in range(len(seg)):
                    if cls[i] != 0:
                        d[cls[i]] += score[i]
                d = d / d.sum() if d.sum() > 0 else np.eye(1, C, 1).ravel()
            recs[stage].append(d.tolist())
        if (qi + 1) % 20 == 0:
            print(f"done {qi + 1}/{len(prompts)}", flush=True)

    y = np.array(y)
    n_c = int(y.sum()); n_w = len(y) - n_c
    results = {}
    for stage in stages:
        D = np.array(recs[stage], dtype=np.float64)
        p1 = D[y == 1].mean(0); p0 = D[y == 0].mean(0)
        eps = 1e-12
        js = 0.5 * (np.sum(p1 * np.log((p1 + eps) / (0.5 * (p1 + p0) + eps))) +
                    np.sum(p0 * np.log((p0 + eps) / (0.5 * (p1 + p0) + eps))))
        diff = p1 - p0
        order = np.argsort(-np.abs(diff))[:10]
        topdiff = [{"class": id_to_lex.get(int(i), str(i)), "correct": float(p1[i]),
                    "wrong": float(p0[i]), "diff": float(diff[i])} for i in order]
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
        results[stage] = {"js": float(js), "auc": float(np.mean(aucs)) if aucs else float("nan"),
                          "top_class_diff": topdiff}

    out = {"n": len(prompts), "n_correct": n_c, "n_wrong": n_w, "lex_table": lex_path.name,
           "layers": LAYERS, "stages": results}
    out_path = Path(args.out) if args.out else ROOT / "artifacts" / f"h3_layer_attribution_{args.tag}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({s: {"js": results[s]["js"], "auc": results[s]["auc"]} for s in stages},
                     ensure_ascii=False, indent=2))
    print("written", out_path)


if __name__ == "__main__":
    main()
