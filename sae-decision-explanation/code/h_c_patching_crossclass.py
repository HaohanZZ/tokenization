"""线 ① 补完：跨类 prompt patching + 携带交换信号的特征分析。

- 跨类 pairs：recipient=capital(location) 与 donor=attribute/animal/quantity/state/time 等
- 在 L14_prelast：全量残差 patch、全 union 特征 patch、donor 类特征 patch、recipient 类特征 patch、random、top-diff 特征 patch
- 统计 top-diff 特征的语义类分布（到底哪些类在携带交换信号）
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

MODEL_DIR = "F:/models/qwen3-1.7b"
LAYER = 14


def main():
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS
    from ground_qwen import build_sae

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id2lex = {v: k for k, v in lexname_to_id.items()}
    t2l = {int(k): v for k, v in ttl["token_to_lex"].items()}
    fmap = json.loads((ROOT / "artifacts" / "grounding_qwen3_L14_map.json").read_text(encoding="utf-8"))
    dom = np.array(fmap["dom_class"], dtype=np.int64)
    elig = np.array(fmap["eligible"], dtype=bool)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    sae = build_sae("cuda")
    W_dec = sae.W_dec.detach().float()
    layer = model.model.layers[LAYER]

    extra = [
        ("The color of the sky on a clear day is", "blue"),
        ("The color of grass is", "green"),
        ("The opposite of left is", "right"),
        ("A baby dog is called a", "puppy"),
        ("A baby cat is called a", "kitten"),
        ("Two plus two equals", "four"),
        ("The opposite of hot is", "cold"),
        ("The opposite of day is", "night"),
        ("The opposite of big is", "small"),
    ]
    all_prompts = [(f"The capital of {c} is", cap) for c, cap in CAPITALS] + extra

    items = []
    with torch.no_grad():
        for prompt, ans in all_prompts:
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            exp_ids = tok(" " + ans, add_special_tokens=False)["input_ids"]
            if not exp_ids:
                continue
            exp_tok = int(exp_ids[0])
            inp = ids.unsqueeze(0).to("cuda")
            out = model(input_ids=inp, output_hidden_states=True)
            if int(out.logits[0, -1].float().argmax()) != exp_tok:
                continue
            # 答案语义类：答案 token 的类；无则跳过
            acls = t2l.get(exp_tok, 0)
            if acls in (0, 1):
                continue
            items.append({"prompt": prompt, "ans": ans, "exp_tok": exp_tok, "cls": acls,
                          "ids": ids.tolist(),
                          "h14": out.hidden_states[LAYER + 1][0, -2].clone()})  # prelast
    loc_cls = lexname_to_id["noun.location"]
    recs = [it for it in items if it["cls"] == loc_cls]
    dons = [it for it in items if it["cls"] != loc_cls]
    print(f"items: recipient(location)={len(recs)}, donor(other class)={len(dons)}", flush=True)
    if not recs or not dons:
        print("not enough items"); return

    def run_patch(rec, h_new, pos=-2):
        inp = torch.tensor([rec["ids"]], device="cuda")

        def hook(module, inputs, output):
            if isinstance(output, tuple):
                t = output[0].clone()
                if t.dim() == 3:
                    t[0, pos, :] = h_new.to(t.dtype)
                else:
                    t[pos, :] = h_new.to(t.dtype)
                return (t,) + tuple(output[1:])
            t = output.clone()
            if t.dim() == 3:
                t[0, pos, :] = h_new.to(t.dtype)
            else:
                t[pos, :] = h_new.to(t.dtype)
            return t
        hd = layer.register_forward_hook(hook)
        try:
            with torch.no_grad():
                lo = model(input_ids=inp).logits[0, -1].float()
        finally:
            hd.remove()
        return int(lo.argmax())

    rng = np.random.default_rng(0)
    stats = {k: [0, 0] for k in ("residual", "all_union", "donor_cls", "rec_cls", "random", "top_diff")}
    topdiff_class_counter = Counter()
    n_pairs = 0

    for i, rec in enumerate(recs):
        don = dons[i % len(dons)]
        hA = rec["h14"].float(); hB = don["h14"].float()
        with torch.no_grad():
            aA = sae.encode(hA.view(1, 1, -1)).view(-1).float()
            aB = sae.encode(hB.view(1, 1, -1)).view(-1).float()
        union = torch.nonzero((aA > 0) | (aB > 0), as_tuple=False).view(-1).cpu().numpy()
        if len(union) == 0:
            continue
        n_pairs += 1

        def check(name, h):
            stats[name][1] += 1
            if run_patch(rec, h) == don["exp_tok"]:
                stats[name][0] += 1

        # full residual
        check("residual", hB.to(torch.bfloat16))
        # feature subsets
        dcls = don["cls"]; rcls = rec["cls"]
        dset = [f for f in union if dom[f] == dcls]
        rset = [f for f in union if dom[f] == rcls]
        rnd = list(rng.choice([f for f in union if f not in set(dset) and f not in set(rset)],
                              size=min(max(1, len(dset)), max(1, len(union))), replace=False))

        def patch_feats(S):
            ft = torch.tensor(list(S), device="cuda", dtype=torch.long)
            delta = ((aB[ft] - aA[ft]).unsqueeze(1) * W_dec[ft]).sum(0)
            return (hA + delta).to(torch.bfloat16)

        check("all_union", patch_feats(union))
        if dset:
            check("donor_cls", patch_feats(dset))
        if rset:
            check("rec_cls", patch_feats(rset))
        if len(rnd):
            check("random", patch_feats(rnd))
        # top-diff features
        diff = (aB - aA).abs()
        top = union[np.argsort(-diff[union].cpu().numpy())[:20]]
        check("top_diff", patch_feats(top))
        for f in top:
            topdiff_class_counter[id2lex.get(int(dom[f]), str(int(dom[f])))] += 1

    out = {"n_pairs": n_pairs,
           "flip_rates": {k: {"flip": v[0], "total": v[1], "rate": v[0] / max(1, v[1])}
                          for k, v in stats.items()},
           "topdiff_class_distribution": dict(topdiff_class_counter.most_common(15))}
    (ROOT / "artifacts" / "h_c_patching_crossclass.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
