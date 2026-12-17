"""实验三 P0-1：SAE 重构误差 vs 残差 patch 分解。

在 Qwen3-1.7B-Base + SAE L14 的 50 对首都题（recipient i, donor i+1）上，
取 L14 prelast 的残差 hA/hB，用 SAE 重构 hhat = a @ W_dec + b_dec，分解：
    dh      = hB - hA
            = (hhatB - hhatA) + ((hB - hhatB) - (hA - hhatA))
            = dh_sae          + de
然后分别把 full / dh_sae / de / hhatB / hhatA / 同范数随机方向 patch 回 recipient，
测 flip-to-donor、donor logit/prob 变化。

输出：artifacts/h3_sae_decomposition.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from h3_common import (LAYER, POS, build_sae, collect_items, load_model_and_tokenizer,
                       make_pairs, run_patch)


def main():
    import numpy as np
    import torch

    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tok, model = load_model_and_tokenizer()
    items = collect_items(tok, model)
    pairs = make_pairs(items)
    print(f"correct items={len(items)} pairs={len(pairs)}", flush=True)

    sae = build_sae("cuda")
    W_dec = sae.W_dec.detach().float()
    b_dec = sae.b_dec.detach().float()

    METHODS = ["full_residual", "sae_part", "err_part", "donor_recon", "rec_recon", "random_dir"]
    agg = {m: {"flip": 0, "total": 0, "donor_logit": [], "donor_prob": [], "donor_gain": []}
           for m in METHODS}
    norm_stats = {k: [] for k in [
        "h_norm", "err_ratio_A", "err_ratio_B", "recon_mse",
        "dh_norm", "dh_sae_norm", "de_norm",
        "dh_sae_ratio", "de_ratio", "cos_sae_dh", "cos_err_dh",
    ]}
    per_pair = []

    with torch.no_grad():
        for pi, (ri, di) in enumerate(pairs):
            rec, don = items[ri], items[di]
            hA = rec["h14"][POS].float().cuda()
            hB = don["h14"][POS].float().cuda()
            aA = sae.encode(hA.view(1, 1, -1)).view(-1).float()
            aB = sae.encode(hB.view(1, 1, -1)).view(-1).float()
            hhatA = aA @ W_dec + b_dec
            hhatB = aB @ W_dec + b_dec
            eA = hA - hhatA
            eB = hB - hhatB
            dh = hB - hA
            dh_sae = hhatB - hhatA
            de = eB - eA

            # norm stats
            hn = float(hA.norm().item())
            dhn = float(dh.norm().item()) + 1e-12
            stats = {
                "h_norm": hn,
                "err_ratio_A": float(eA.norm().item() / (hn + 1e-12)),
                "err_ratio_B": float(eB.norm().item() / (float(hB.norm().item()) + 1e-12)),
                "recon_mse": float(((hhatA - hA) ** 2).mean().item()),
                "dh_norm": float(dh.norm().item()),
                "dh_sae_norm": float(dh_sae.norm().item()),
                "de_norm": float(de.norm().item()),
                "dh_sae_ratio": float(dh_sae.norm().item() / dhn),
                "de_ratio": float(de.norm().item() / dhn),
                "cos_sae_dh": float(torch.nn.functional.cosine_similarity(dh_sae, dh, dim=0).item()),
                "cos_err_dh": float(torch.nn.functional.cosine_similarity(de, dh, dim=0).item()),
            }
            for k, v in stats.items():
                norm_stats[k].append(v)

            # clean baseline (recipient clean forward)
            inp = torch.tensor([rec["ids"]], device="cuda")
            base_logits = model(input_ids=inp).logits[0, -1].float()
            base_donor_logit = float(base_logits[don["exp_tok"]].item())
            base_donor_prob = float(torch.softmax(base_logits, -1)[don["exp_tok"]].item())
            clean_pred = int(base_logits.argmax())
            assert clean_pred == rec["exp_tok"]

            # random direction with same norm as dh
            rv = torch.randn_like(dh)
            rv = rv / (rv.norm() + 1e-12) * dh.norm()

            h_new = {
                "full_residual": hB,
                "sae_part": hA + dh_sae,
                "err_part": hA + de,
                "donor_recon": hhatB,
                "rec_recon": hhatA,
                "random_dir": hA + rv,
            }
            rec_out = {"pair": pi, "recipient": rec["prompt"], "donor": don["prompt"],
                       "donor_token": tok.decode([don["exp_tok"]]), "base_donor_logit": base_donor_logit,
                       "base_donor_prob": base_donor_prob, "norms": stats, "methods": {}}
            for m in METHODS:
                pred, dlogit, dprob = run_patch(model, rec["ids"], h_new[m], donor_tok=don["exp_tok"])
                flip = bool(pred == don["exp_tok"])
                agg[m]["total"] += 1
                agg[m]["flip"] += int(flip)
                agg[m]["donor_logit"].append(dlogit)
                agg[m]["donor_prob"].append(dprob)
                agg[m]["donor_gain"].append(dlogit - base_donor_logit)
                rec_out["methods"][m] = {"flip": flip, "donor_logit": dlogit, "donor_prob": dprob}
            per_pair.append(rec_out)
            if (pi + 1) % 10 == 0:
                print(f"done {pi + 1}/{len(pairs)}", flush=True)

    methods_out = {}
    for m in METHODS:
        a = agg[m]
        n = max(1, a["total"])
        methods_out[m] = {
            "n": a["total"], "flip": a["flip"], "flip_rate": a["flip"] / n,
            "mean_donor_logit": float(np.mean(a["donor_logit"])),
            "mean_donor_prob": float(np.mean(a["donor_prob"])),
            "mean_donor_gain": float(np.mean(a["donor_gain"])),
        }

    out = {
        "meta": {
            "model": "Qwen/Qwen3-1.7B-Base", "sae": "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
            "sae_layer": LAYER, "sae_k": 50, "position": "prelast (-2)", "layer_hidden": "after block 14 (hook_resid_post)",
            "n_items": len(items), "n_pairs": len(pairs), "seed": 0,
            "source": "code/h3_sae_decomposition.py",
        },
        "norm_stats": {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
                       for k, v in norm_stats.items()},
        "methods": methods_out,
        "per_pair": per_pair,
    }
    out_path = ROOT / "artifacts" / "h3_sae_decomposition.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"norm_stats": out["norm_stats"], "methods": methods_out}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
