"""诊断：OLMoE L8 残差差的 SAE 分解（验证 all_union 低翻转是真实现象还是 bug）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/mnt/moe_exp")
MODEL_DIR = "/root/models/OLMoE"
LEX = "/mnt/moe_exp/token_to_lex_olmoe.json"
SAE_PT = "/root/moe_work/global_sae.pt"
LAYER = 8


def main():
    import numpy as np
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True,
        use_kernels=False)
    model.config._experts_implementation = "eager"; model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ckpt = torch.load(SAE_PT, map_location="cpu", weights_only=False)
    d_sae, k, scale = int(ckpt["d_sae"]), int(ckpt["k"]), float(ckpt["scale"])
    W_enc = ckpt["state_dict"]["W_enc"].float().cuda()
    b_enc = ckpt["state_dict"]["b_enc"].float().cuda()
    W_dec = ckpt["state_dict"]["W_dec"].float().cuda()
    b_dec = ckpt["state_dict"]["b_dec"].float().cuda()

    def encode(x):
        pre = (x / scale) @ W_enc + b_enc
        vals, idx = torch.topk(pre, k, dim=-1)
        vals = torch.relu(vals)
        return torch.zeros_like(pre).scatter_(1, idx, vals)

    def decode(a):
        return (a @ W_dec + b_dec) * scale

    store = {}
    def hook(module, inputs, output):
        t = output[0] if isinstance(output, tuple) else output
        store["h"] = t.detach().cpu()
    h = model.model.layers[LAYER].register_forward_hook(hook)
    items = []
    with torch.no_grad():
        for country, cap in CAPITALS:
            prompt = f"The capital of {country} is"
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            exp_ids = tok(" " + cap, add_special_tokens=False)["input_ids"]
            if not exp_ids: continue
            exp_tok = int(exp_ids[0])
            inp = ids.unsqueeze(0).cuda()
            out = model(input_ids=inp, use_cache=False)
            if int(out.logits[0, -1].float().argmax()) != exp_tok: continue
            items.append({"prompt": prompt, "exp_tok": exp_tok, "ids": ids.tolist(),
                          "h": store["h"][0].float(), "cap": cap})
            if len(items) >= 15: break
    h.remove()
    print("items", len(items), flush=True)

    def run_patch(ids, h_new, pos, donor_tok):
        inp = torch.tensor([ids], device="cuda")
        layer_mod = model.model.layers[LAYER]
        def hook2(module, inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            t2 = t.clone(); t2[0, pos, :] = h_new.to(t2.dtype)
            return (t2,) + tuple(output[1:]) if isinstance(output, tuple) else t2
        hd = layer_mod.register_forward_hook(hook2)
        try:
            with torch.no_grad():
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
        finally:
            hd.remove()
        return int(lg.argmax()) == donor_tok

    stats = {}
    for m in ["full", "sae_part", "donor_recon", "err_part", "rec_recon"]:
        stats[m] = [0, 0]
    norms = []
    with torch.no_grad():
        for i in range(len(items) - 1):
            A, B = items[i], items[i + 1]
            hA = A["h"][-2].cuda(); hB = B["h"][-2].cuda()
            aA = encode(hA.unsqueeze(0)).float(); aB = encode(hB.unsqueeze(0)).float()
            hhatA = decode(aA)[0]; hhatB = decode(aB)[0]
            eA = hA - hhatA; eB = hB - hhatB
            dh = hB - hA; dh_sae = hhatB - hhatA; de = eB - eA
            norms.append([float(hA.norm()), float(dh.norm()), float(dh_sae.norm()), float(de.norm()),
                          float(eA.norm()), float(torch.nn.functional.cosine_similarity(dh_sae, dh, dim=0)),
                          float(torch.nn.functional.cosine_similarity(de, dh, dim=0))])
            hs = {"full": hB, "sae_part": hA + dh_sae, "donor_recon": hhatB,
                  "err_part": hA + de, "rec_recon": hhatA}
            for m, hn in hs.items():
                stats[m][1] += 1
                stats[m][0] += int(run_patch(A["ids"], hn, -2, B["exp_tok"]))
    norms = np.array(norms)
    print("norm means: h=%.1f dh=%.1f dh_sae=%.1f de=%.1f eA=%.1f cos_sae=%.2f cos_err=%.2f" % tuple(norms.mean(0)), flush=True)
    print("stats:", {k: f"{v[0]}/{v[1]}={v[0]/max(1,v[1]):.2f}" for k, v in stats.items()}, flush=True)


if __name__ == "__main__":
    main()
