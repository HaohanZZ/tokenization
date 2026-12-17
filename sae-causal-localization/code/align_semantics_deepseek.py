"""DeepSeek-V2-Lite tokenizer 的 WordNet 语义对齐表（整词 + FUNC 类，规则同实验二 v3）。

输入：F:/models/deepseek_v2lite_tok（本地下载的 tokenizer 文件，vocab 50280）
输出：artifacts/token_to_lex_deepseek_v2lite.json
"""
import json
from collections import Counter
from pathlib import Path

from nltk.corpus import wordnet as wn

ROOT = Path(__file__).resolve().parent.parent
TOK_DIR = "F:/models/deepseek_v2lite_tok"
FUNC_WORDS = set("""
a an the this that these those my your his her its our their
i you he she it we they me him them us
and or but nor so yet for of in on at to from by with about into over after before under between through during without within across behind beyond
is am are was were be been being have has had do does did doing done will would shall should can could may might must
not no yes if then than as because although though while when where which who whom whose what why how all any both each few more most other some such
there here up down out off again further once only own same too very just also even still
""".split())


def lexname_of_word(w):
    ss = wn.synsets(w.lower())
    return ss[0].lexname() if ss else None


def is_whole_form(s):
    st = s.strip()
    if len(st) < 2 or not st.isalpha():
        return None
    if s.startswith(" ") or st[0].isupper() or s == st:
        return st.lower()
    return None


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    V = len(tok)
    lexname_to_id = {"NONE": 0, "FUNC": 1}
    token_to_lex = {}
    token_source = {}
    whole = 0
    for tid in range(V):
        s = tok.decode([tid])
        w = is_whole_form(s)
        if w is None:
            continue
        whole += 1
        if w in FUNC_WORDS:
            token_to_lex[str(tid)] = 1
            token_source[str(tid)] = "func"
            continue
        ln = lexname_of_word(w)
        if ln is not None:
            if ln not in lexname_to_id:
                lexname_to_id[ln] = len(lexname_to_id)
            token_to_lex[str(tid)] = lexname_to_id[ln]
            token_source[str(tid)] = "wordnet"
    counts = Counter(token_source.values())
    out = {
        "tokenizer": "deepseek-ai/DeepSeek-V2-Lite",
        "rule": "whole-word; FUNC class; WordNet first-sense lexname",
        "lexname_to_id": lexname_to_id,
        "token_to_lex": token_to_lex,
        "token_source": token_source,
        "source_counts": dict(counts),
        "n_covered_tokens": len(token_to_lex),
        "n_whole_candidates": whole,
        "vocab_size": V,
    }
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "token_to_lex_deepseek_v2lite.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"vocab={V} whole={whole} covered={len(token_to_lex)} sources={dict(counts)} classes={len(lexname_to_id)}")


if __name__ == "__main__":
    main()
