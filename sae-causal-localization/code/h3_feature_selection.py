"""实验三 P0-2：数据驱动的因果特征子集 patching（top-k + greedy）。

在 Qwen3-1.7B-Base + SAE L14 的 50 对首都题上（L14 prelast），不再按语义类筛特征：
1) 对每对算 donor 答案 logit 对 h_A 的梯度 g = d logit_donor / d h|_(L14,prelast)；
2) 给 union 内每个特征打分 score_f = (act_B[f]-act_A[f]) * (W_dec[f] · g)（一阶 logit 贡献）；
   以及基线排序：|score|、|Δact|、|Δact|*||W_dec||、随机；
3) 按各排序取 top-k（k=1,2,3,5,10,20,50）做 feature patching：
   h' = h_A + Σ_{f∈S} (act_B[f]-act_A[f]) W_dec[f]，测 flip-to-donor 与 donor logit；
4) greedy：每步从 grad_signed 排序的剩余 top-M 候选中，实际前向选 donor logit 最大者，
   最多 K 步（默认 M=6, K=10），记录每步的 flip/logit 与选中特征语义类。

输出：artifacts/h3_feature_selection.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from h3_common import (LAYER, POS, build_sae, collect_items, load_model_and_tokenizer,
                       make_pairs, run_patch, run_patch_with_leaf_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--greedy_m", type=int, default=6)
    ap.add_argument("--greedy_k", type=int, default=10)
    ap.add_argument("--out", default="artifacts/h3_feature_selection.json")
    args = ap.parse_args()

    import numpy as np
    import torch

    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tok, model = load_model_and_tokenizer()
    items = collect_items(tok, model)
    pairs = make_pairs(items)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    print(f"correct items={len(items)} pairs={len(pairs)}", flush=True)

    sae = build_sae("cuda")
    W_dec = sae.W_dec.detach().float()
    W_norm = W_dec.norm(dim=1)

    # 语义类信息（仅用于报告选中的特征是什么类）
    try:
        fmap = json.loads((ROOT.parent / "实验二-SAE决策解释" / "artifacts" / "grounding_qwen3_L14_map.json").read_text(encoding="utf-8"))
        dom = np.array(fmap["dom_class"], dtype=np.int64)
        enr = np.array(fmap["enrichment"], dtype=np.float64)
        id2lex = {int(k): v for k, v in fmap.get("id_to_lex", {}).items()}
    except Exception:
        dom, enr, id2lex = None, None, {}

    KS = [1, 2, 3, 5, 10, 20, 50]
    RANKINGS = ["grad_signed", "grad_abs", "delta_abs", "delta_norm", "random"]
    cond_keys = [f"{r}@k={k}" for r in RANKINGS for k in KS] + ["all_union", "class_donor"]
    agg = {c: {"flip": 0, "total": 0, "donor_logit": [], "donor_prob": [], "donor_gain": [], "n_feats": []}
           for c in cond_keys}
    greedy_steps = [{"flip": 0, "total": 0, "donor_logit": [], "donor_prob": [], "donor_gain": [], "n_feats": []}
                    for _ in range(args.greedy_k)]
    greedy_selected_counter = Counter()
    greedy_pair_paths = []
    pair_meta = []

    with torch.no_grad():
        for pi, (ri, di) in enumerate(pairs):
            rec, don = items[ri], items[di]
            hA = rec["h14"][POS].float().cuda()
            hB = don["h14"][POS].float().cuda()
            aA = sae.encode(hA.view(1, 1, -1)).view(-1).float()
            aB = sae.encode(hB.view(1, 1, -1)).view(-1).float()
            union_t = torch.nonzero((aA > 0) | (aB > 0), as_tuple=False).view(-1)
            union = union_t.cpu().numpy()
            U = len(union)
            if U == 0:
                continue
            du = (aB[union_t] - aA[union_t]).float()  # Δact
            Wd = W_dec[union_t]                        # (U, d)
            delta_vecs = du.unsqueeze(1) * Wd           # (U, d)

            # clean baseline (no hook)
            inp = torch.tensor([rec["ids"]], device="cuda")
            base_logits = model(input_ids=inp).logits[0, -1].float()
            base_dl = float(base_logits[don["exp_tok"]].item())

            # gradient wrt hA at L14 prelast (clean recipient forward with leaf=hA)
            _, g = run_patch_with_leaf_grad(model, rec["ids"], don["exp_tok"], hA)
            dots = (Wd @ g)                      # (U,)
            scores = du * dots                   # signed predicted donor-logit contribution
            scores_np = scores.detach().cpu().numpy()
            du_np = du.detach().cpu().numpy()
            wn_np = W_norm[union_t].detach().cpu().numpy()

            order = {
                "grad_signed": np.argsort(-scores_np),
                "grad_abs": np.argsort(-np.abs(scores_np)),
                "delta_abs": np.argsort(-np.abs(du_np)),
                "delta_norm": np.argsort(-np.abs(du_np) * wn_np),
                "random": rng.permutation(U),
            }

            def eval_subset(idx_local):
                if len(idx_local) == 0:
                    return False, base_dl, float(torch.softmax(base_logits, -1)[don["exp_tok"]].item())
                sel = torch.tensor(idx_local, device="cuda", dtype=torch.long)
                h_new = hA + delta_vecs[sel].sum(0)
                pred, dl, dp = run_patch(model, rec["ids"], h_new, donor_tok=don["exp_tok"])
                return bool(pred == don["exp_tok"]), dl, dp

            # donor answer class baseline (if answer token mapped to a class)
            ttl = None
            try:
                if not hasattr(main, "_ttl"):
                    main._ttl = json.loads((ROOT.parent / "实验二-SAE决策解释" / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
                ttl = main._ttl
            except Exception:
                pass
            if ttl is not None and dom is not None:
                don_cls = int(ttl["token_to_lex"].get(str(don["exp_tok"]), 0))
                cls_idx = np.where(dom[union] == don_cls)[0] if don_cls not in (0,) else np.array([], dtype=int)
            else:
                cls_idx = np.array([], dtype=int)

            # top-k sweep
            for rname in RANKINGS:
                o = order[rname]
                for k in KS:
                    sel = o[:min(k, U)]
                    flip, dl, dp = eval_subset(sel)
                    ck = f"{rname}@k={k}"
                    agg[ck]["total"] += 1
                    agg[ck]["flip"] += int(flip)
                    agg[ck]["donor_logit"].append(dl)
                    agg[ck]["donor_prob"].append(dp)
                    agg[ck]["donor_gain"].append(dl - base_dl)
                    agg[ck]["n_feats"].append(len(sel))
            # all union & donor-class
            flip, dl, dp = eval_subset(np.arange(U))
            agg["all_union"]["total"] += 1; agg["all_union"]["flip"] += int(flip)
            agg["all_union"]["donor_logit"].append(dl); agg["all_union"]["donor_prob"].append(dp)
            agg["all_union"]["donor_gain"].append(dl - base_dl); agg["all_union"]["n_feats"].append(U)
            if len(cls_idx) > 0:
                flip, dl, dp = eval_subset(cls_idx)
                agg["class_donor"]["total"] += 1; agg["class_donor"]["flip"] += int(flip)
                agg["class_donor"]["donor_logit"].append(dl); agg["class_donor"]["donor_prob"].append(dp)
                agg["class_donor"]["donor_gain"].append(dl - base_dl); agg["class_donor"]["n_feats"].append(len(cls_idx))

            # greedy (pool = top-M remaining by grad_signed)
            g_order = order["grad_signed"]
            selected = []
            path = []
            for step in range(args.greedy_k):
                remaining = [int(i) for i in g_order if int(i) not in selected]
                if not remaining:
                    break
                cands = remaining[:args.greedy_m]
                best = None
                for c in cands:
                    flip, dl, dp = eval_subset(selected + [c])
                    if best is None or dl > best[1]:
                        best = (c, dl, dp, flip)
                if best is None:
                    break
                c, dl, dp, flip = best
                selected.append(c)
                fid = int(union[c])
                dom_c = id2lex.get(int(dom[fid]), "?") if dom is not None else "?"
                greedy_selected_counter[dom_c] += 1
                st = greedy_steps[step]
                st["total"] += 1; st["flip"] += int(flip)
                st["donor_logit"].append(dl); st["donor_prob"].append(dp)
                st["donor_gain"].append(dl - base_dl); st["n_feats"].append(len(selected))
                path.append({
                    "step": step + 1, "feature": fid, "class": dom_c,
                    "enrich": float(enr[fid]) if enr is not None else None,
                    "delta_act": float(du_np[c]), "grad_score": float(scores_np[c]),
                    "flip": bool(flip), "donor_logit": dl, "donor_prob": dp,
                })
            greedy_pair_paths.append({
                "pair": pi, "recipient": rec["prompt"], "donor": don["prompt"],
                "donor_token": tok.decode([don["exp_tok"]]), "union_size": U,
                "base_donor_logit": base_dl, "path": path,
            })
            pair_meta.append({
                "pair": pi, "union_size": U, "grad_dot_std": float(dots.std().item()),
                "grad_scores_abs_mean": float(np.abs(scores_np).mean()),
            })
            if (pi + 1) % 10 == 0:
                print(f"done {pi + 1}/{len(pairs)}", flush=True)

    def summarize(d):
        n = max(1, d["total"])
        return {
            "n": d["total"], "flip": d["flip"], "flip_rate": d["flip"] / n,
            "mean_donor_logit": float(np.mean(d["donor_logit"])) if d["donor_logit"] else None,
            "mean_donor_prob": float(np.mean(d["donor_prob"])) if d["donor_prob"] else None,
            "mean_donor_gain": float(np.mean(d["donor_gain"])) if d["donor_gain"] else None,
            "mean_n_feats": float(np.mean(d["n_feats"])) if d["n_feats"] else None,
        }

    out = {
        "meta": {
            "model": "Qwen/Qwen3-1.7B-Base", "sae": "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
            "sae_layer": LAYER, "sae_k": 50, "position": "prelast (-2)",
            "layer_hidden": "after block 14 (hook_resid_post)",
            "n_items": len(items), "n_pairs": len(pairs), "greedy_m": args.greedy_m,
            "greedy_k": args.greedy_k, "seed": 0,
            "score_definition": "score_f = (act_B[f]-act_A[f]) * (W_dec[f] dot g), g = d logit_donor/dh_A",
            "source": "code/h3_feature_selection.py",
        },
        "conditions": {k: summarize(v) for k, v in agg.items()},
        "greedy_steps": [summarize(d) for d in greedy_steps],
        "greedy_selected_class_distribution": dict(greedy_selected_counter.most_common()),
        "union_size": {
            "mean": float(np.mean([p["union_size"] for p in pair_meta])) if pair_meta else None,
            "min": int(min([p["union_size"] for p in pair_meta])) if pair_meta else None,
            "max": int(max([p["union_size"] for p in pair_meta])) if pair_meta else None,
        },
        "greedy_pairs": greedy_pair_paths,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", out_path, flush=True)
    for r in RANKINGS:
        print(r, {k: round(out["conditions"][f"{r}@k={k}"]["flip_rate"], 3) for k in KS}, flush=True)
    print("all_union", out["conditions"]["all_union"]["flip_rate"],
          "class_donor", out["conditions"]["class_donor"]["flip_rate"], flush=True)
    print("greedy steps", [round(s["flip_rate"], 3) for s in out["greedy_steps"]], flush=True)
    print("greedy classes", out["greedy_selected_class_distribution"], flush=True)


if __name__ == "__main__":
    main()
