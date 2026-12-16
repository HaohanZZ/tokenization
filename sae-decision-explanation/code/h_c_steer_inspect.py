"""H-C 观察：α=200 steering 后 top-1 输出变成什么词（类特异性检验）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

MODEL_DIR = "F:/models/qwen3-1.7b"


def main():
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from h_b_factual_qwen import CAPITALS
    from ground_qwen import build_sae, LAYER

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    id2lex = {v: k for k, v in ttl["lexname_to_id"].items()}
    t2l = {int(k): v for k, v in ttl["token_to_lex"].items()}
    fm = json.loads((ROOT / "artifacts" / "grounding_qwen3_L14_map.json").read_text(encoding="utf-8"))
    dom = np.array(fm["dom_class"]); enr = np.array(fm["enrichment"]); elig = np.array(fm["eligible"])

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    sae = build_sae("cuda")
    W = sae.W_dec.detach().float()
    layer = model.model.layers[LAYER]

    def dircls(cid):
        fs = np.where(dom == cid)[0]
        fs = fs[elig[fs]]
        fs = fs[np.argsort(-enr[fs])[:30]]
        d = W[torch.tensor(fs, device="cuda")].mean(0)
        return d / (d.norm() + 1e-9)

    c_loc = ttl["lexname_to_id"]["noun.location"]
    c_ani = ttl["lexname_to_id"]["noun.animal"]
    c_sub = ttl["lexname_to_id"]["noun.substance"]
    dirs = {"loc": dircls(c_loc), "animal": dircls(c_ani), "substance": dircls(c_sub)}
    rng = np.random.default_rng(1)
    dirs["random"] = torch.tensor(W.cpu().numpy()[rng.choice(np.where(elig)[0], 30)].mean(0),
                                  device="cuda").float()
    dirs["random"] = dirs["random"] / (dirs["random"].norm() + 1e-9)

    def steer(h_last, inp, direction, alpha=200.0):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                hs = output[0].clone()
                if hs.dim() == 3:
                    hs[0, -1, :] = (h_last + alpha * direction).to(hs.dtype)
                else:
                    hs[-1, :] = (h_last + alpha * direction).to(hs.dtype)
                return (hs,) + tuple(output[1:])
            hs = output.clone()
            if hs.dim() == 3:
                hs[0, -1, :] = (h_last + alpha * direction).to(hs.dtype)
            else:
                hs[-1, :] = (h_last + alpha * direction).to(hs.dtype)
            return hs
        hd = layer.register_forward_hook(hook)
        try:
            with torch.no_grad():
                lo = model(input_ids=inp).logits[0, -1].float()
        finally:
            hd.remove()
        return int(lo.argmax()), float(lo.max())

    used = 0
    for country, exp in CAPITALS[:12]:
        if used >= 8:
            break
        prompt = f"The capital of {country} is"
        inp = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        exp0 = tok(" " + exp, add_special_tokens=False)["input_ids"][0]
        with torch.no_grad():
            out = model(input_ids=inp, output_hidden_states=True)
            base_logits = out.logits[0, -1].float()
            if int(base_logits.argmax()) != exp0:
                continue
            h_last = out.hidden_states[LAYER + 1][0, -1, :].clone()
            p_exp = float(torch.softmax(base_logits, -1)[exp0])
        used += 1
        line = f"{prompt!r:45} exp={exp!r:12} p={p_exp:.2f} |"
        for name, d in dirs.items():
            tid, sc = steer(h_last, inp, d)
            s = tok.decode([tid]).strip()
            lex = id2lex.get(t2l.get(tid, 0), "NONE")
            line += f" {name}->{s!r}({lex[:12]})"
        print(line, flush=True)


if __name__ == "__main__":
    main()
