"""H-B（Qwen3-1.7B）：事实问答中「正确 vs 错误」决策的语义类级归因。

- 事实题集：国家首都 + 化学元素符号（约 90 条），cloze 形式，top-1 是否等于 expected 首 token；
- 归因：最后一位置注意力（各层各头平均）→ 聚合到语义类（token_to_lex_qwen3.json）；
- 比较正确/错误两组：JS、逐类差异、5 折 CV logistic AUC。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/qwen3-1.7b"

CAPITALS = [
    ("France", "Paris"), ("Italy", "Rome"), ("Japan", "Tokyo"), ("Germany", "Berlin"),
    ("Spain", "Madrid"), ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Brazil", "Brasilia"),
    ("Egypt", "Cairo"), ("Argentina", "Buenos Aires"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
    ("Poland", "Warsaw"), ("Greece", "Athens"), ("Turkey", "Ankara"), ("India", "New Delhi"),
    ("China", "Beijing"), ("South Korea", "Seoul"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("Ukraine", "Kyiv"), ("Portugal", "Lisbon"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
    ("Austria", "Vienna"), ("Switzerland", "Bern"), ("Belgium", "Brussels"),
    ("Netherlands", "Amsterdam"), ("Ireland", "Dublin"), ("New Zealand", "Wellington"),
    ("Russia", "Moscow"), ("Mexico", "Mexico City"), ("Chile", "Santiago"), ("Peru", "Lima"),
    ("Colombia", "Bogota"), ("Cuba", "Havana"), ("Morocco", "Rabat"), ("Kenya", "Nairobi"),
    ("Nigeria", "Abuja"), ("South Africa", "Pretoria"), ("Pakistan", "Islamabad"),
    ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"), ("Philippines", "Manila"),
    ("Singapore", "Singapore"), ("Hungary", "Budapest"), ("Czechia", "Prague"),
    ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"),
    ("Iceland", "Reykjavik"), ("Saudi Arabia", "Riyadh"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Israel", "Jerusalem"), ("Jordan", "Amman"), ("Lebanon", "Beirut"),
    ("Syria", "Damascus"), ("Afghanistan", "Kabul"), ("Nepal", "Kathmandu"),
    ("Bangladesh", "Dhaka"), ("Sri Lanka", "Colombo"), ("Myanmar", "Naypyidaw"),
    ("Cambodia", "Phnom Penh"), ("Laos", "Vientiane"), ("Mongolia", "Ulaanbaatar"),
    ("Kazakhstan", "Astana"), ("Uzbekistan", "Tashkent"), ("Georgia", "Tbilisi"),
    ("Armenia", "Yerevan"), ("Azerbaijan", "Baku"),
]

ELEMENTS = [
    ("gold", "Au"), ("silver", "Ag"), ("iron", "Fe"), ("copper", "Cu"),
    ("sodium", "Na"), ("potassium", "K"), ("calcium", "Ca"), ("carbon", "C"),
    ("oxygen", "O"), ("nitrogen", "N"), ("helium", "He"), ("neon", "Ne"),
    ("uranium", "U"), ("lead", "Pb"), ("mercury", "Hg"), ("tin", "Sn"),
    ("zinc", "Zn"), ("chlorine", "Cl"), ("sulfur", "S"), ("hydrogen", "H"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/h_b_factual_qwen.json")
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    C = len(lexname_to_id)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="eager")
    model.eval()

    prompts = []
    for country, cap in CAPITALS:
        prompts.append((f"The capital of {country} is", cap))
    for elem, sym in ELEMENTS:
        prompts.append((f"The chemical symbol for {elem} is", sym))

    recs = []
    with torch.no_grad():
        for prompt, expected in prompts:
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            inp = ids.unsqueeze(0).to("cuda")
            out = model(input_ids=inp, output_attentions=True)
            logits = out.logits[0, -1].float()
            pred = int(logits.argmax())
            exp_ids = tok(" " + expected, add_special_tokens=False)["input_ids"]
            exp_first = int(exp_ids[0]) if exp_ids else -1
            correct = (pred == exp_first)

            # attention: avg over layers & heads, last query
            pats = []
            for l in range(len(out.attentions)):
                a = out.attentions[l][0]  # (heads, T, T)
                pats.append(a.float().mean(0).cpu().numpy())
            attn = np.mean(pats, axis=0)[-1]  # (T,)
            # rollout
            L = inp.shape[1]
            R = 0.5 * np.eye(L) + 0.5 * pats[0]
            for l in range(1, len(pats)):
                R = (0.5 * np.eye(L) + 0.5 * pats[l]) @ R
            roll = R[-1]
            seg = ids.tolist()
            cls = np.array([token_to_lex.get(int(t), 0) for t in seg], dtype=np.int64)

            def agg(w):
                d = np.zeros(C)
                for i in range(L):
                    if cls[i] != 0:
                        d[cls[i]] += w[i]
                s = d.sum()
                return d / s if s > 0 else (d if False else np.eye(1, C, 1).ravel())

            recs.append({"prompt": prompt, "expected": expected, "pred": tok.decode([pred]),
                         "correct": bool(correct),
                         "dists": {"attn": agg(attn).tolist(), "rollout": agg(roll).tolist()}})

    y = np.array([1 if r["correct"] else 0 for r in recs], dtype=np.int64)
    n_c = int(y.sum()); n_w = len(y) - n_c
    print(f"n={len(recs)} correct={n_c} wrong={n_w}", flush=True)

    def cv_auc(D):
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(y))
        folds = np.array_split(idx, 5)
        aucs = []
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
        return float(np.mean(aucs)) if aucs else float("nan")

    out = {"n": len(recs), "n_correct": n_c, "n_wrong": n_w, "methods": {}}
    for m in ["attn", "rollout"]:
        D = np.array([r["dists"][m] for r in recs], dtype=np.float64)
        p1 = D[y == 1].mean(0); p0 = D[y == 0].mean(0)
        eps = 1e-12
        js = 0.5 * (np.sum(p1 * np.log((p1 + eps) / (0.5 * (p1 + p0) + eps))) +
                    np.sum(p0 * np.log((p0 + eps) / (0.5 * (p1 + p0) + eps))))
        diff = p1 - p0
        order = np.argsort(-np.abs(diff))[:10]
        out["methods"][m] = {
            "js": float(js), "auc": cv_auc(D),
            "top_class_diff": [{"class": id_to_lex.get(int(i), str(i)),
                                "correct": float(p1[i]), "wrong": float(p0[i]),
                                "diff": float(diff[i])} for i in order],
        }
    out["examples"] = [{"prompt": r["prompt"], "expected": r["expected"], "pred": r["pred"],
                        "correct": r["correct"]} for r in recs[:10]]
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, ensure_ascii=False, indent=2)[:2500])
    print("saved", args.out)


if __name__ == "__main__":
    main()
