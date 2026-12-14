"""汇总四变体训练结果（metrics.json + probe.json）为 markdown 表。

用法：python summarize_results.py --runs runs --out summary.md
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="summary.md")
    args = ap.parse_args()

    rows = []
    for d in sorted(Path(args.runs).glob("*")):
        if not d.is_dir() or "smoke" in d.name:
            continue
        m = d / "metrics.json"
        if not m.exists():
            continue
        met = json.loads(m.read_text())
        probe = None
        p = d / "probe.json"
        if p.exists():
            probe = json.loads(p.read_text())
        rows.append((met, probe))

    if not rows:
        print("no metrics found")
        return

    base = next((m for m, _ in rows if m["variant"] == "bpe"), None)
    lines = [
        "| 变体 | seed | 参数量 | tokens | val loss | val BPB | ΔBPB vs BPE | 训练分钟 | morph loss | plain loss |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, probe in rows:
        delta = ""
        if base and m["variant"] != "bpe":
            delta = f"{m['val_bpb'] - base['val_bpb']:+.4f}"
        ml = f"{probe['morph_loss']:.4f}" if probe else "—"
        pl = f"{probe['plain_loss']:.4f}" if probe else "—"
        lines.append(
            f"| {m['variant']} | {m['seed']} | {m['params']/1e6:.1f}M | "
            f"{m['tokens_seen']/1e6:.0f}M | {m['val_loss_nats']:.4f} | "
            f"{m['val_bpb']:.4f} | {delta} | {m['wall_sec']/60:.1f} | {ml} | {pl} |"
        )
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
