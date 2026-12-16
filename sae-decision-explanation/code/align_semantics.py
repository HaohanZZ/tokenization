"""生成 token_id -> lexname_id 语义对齐表（v2：仅整词，过滤子词/单字母碎片）。

规则：
- 只给「整词形式」的 token 贴语义类：
  * 解码串以空格开头（Ġword）且 strip 后是纯字母、长度>=2；或
  * 解码串无空格、首字母大写、纯字母、长度>=2（句首形式）；或
  * 解码串本身是纯字母、长度>=2 且与 WordNet 词条精确匹配（如 'dog'）。
- 其余（子词碎片、标点、单字母）一律 0 = NONE，不做继承（避免伪对齐）。

产出：artifacts/token_to_lex.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from nltk.corpus import wordnet as wn
except Exception as e:  # noqa: BLE001
    print("nltk/wordnet 不可用:", e)
    sys.exit(1)


def lexname_of_word(w):
    ss = wn.synsets(w.lower())
    return ss[0].lexname() if ss else None


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("F:/models/pythia-70m")

    token_to_lex = {}
    lexname_to_id = {"NONE": 0}
    lexname_counter = Counter()
    n_whole_candidates = 0

    for tid in range(tok.vocab_size):
        s = tok.decode([tid])
        if not s:
            continue
        st = s.strip()
        if len(st) < 2 or not st.isalpha():
            continue
        if s.startswith(" "):
            pass  # Ġword
        elif st[0].isupper():
            pass  # sentence-initial form
        elif s == st:
            pass  # standalone word token without leading space
        else:
            continue
        n_whole_candidates += 1
        ln = lexname_of_word(st)
        if ln is None:
            continue
        if ln not in lexname_to_id:
            lexname_to_id[ln] = len(lexname_to_id)
        token_to_lex[str(tid)] = lexname_to_id[ln]
        lexname_counter[ln] += 1

    out = {
        "tokenizer": "EleutherAI/pythia-70m",
        "rule": "v2: whole-word only (space-prefixed / capitalized / exact-word token), alpha len>=2; no subword inheritance",
        "lexname_to_id": lexname_to_id,
        "token_to_lex": token_to_lex,
        "lexname_counts": dict(lexname_counter),
        "n_covered_tokens": len(token_to_lex),
        "n_whole_candidates": n_whole_candidates,
        "vocab_size": tok.vocab_size,
    }
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "token_to_lex_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"语义类数={len(lexname_to_id)}（含 NONE），覆盖 token={len(token_to_lex)}"
          f"/{tok.vocab_size}（整词候选 {n_whole_candidates}）")
    print("top 类:", lexname_counter.most_common(12))


if __name__ == "__main__":
    main()
