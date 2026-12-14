"""FineWeb parquet -> 纯文本（供 BPE 训练）。

用法：
  py -3 -I prepare_fineweb.py <parquet路径...> --out <输出txt> [--max_mb N] [--lang en]

说明：
- 每个 doc 的 text 写一行（doc 之间以换行分隔，BPE 训练按行即按 doc）。
- --max_mb 限制输出文本总量（tokenizer 训练只需样本，不需要全量）。
- 语言列存在时按 --lang 过滤（FineWeb 有 language 列）。
"""
import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquets", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_mb", type=float, default=0, help="输出上限 MB，0=不限")
    ap.add_argument("--lang", default=None, help="语言过滤（如 en），None=不过滤")
    args = ap.parse_args()

    limit = int(args.max_mb * 1024 * 1024) if args.max_mb else 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    n_docs = 0
    n_kept = 0
    with open(out, "w", encoding="utf-8") as f:
        for path in args.parquets:
            tbl = pq.read_table(path)
            col_text = "text" if "text" in tbl.column_names else None
            col_lang = "language" if "language" in tbl.column_names else None
            if col_text is None:
                print(f"[skip] {path}: 无 text 列，列={tbl.column_names}")
                continue
            texts = tbl.column(col_text).to_pylist()
            langs = tbl.column(col_lang).to_pylist() if col_lang else [None] * len(texts)
            for text, lang in zip(texts, langs):
                n_docs += 1
                if args.lang and lang != args.lang:
                    continue
                if not isinstance(text, str) or not text.strip():
                    continue
                line = text.strip() + "\n"
                if limit and written + len(line.encode("utf-8")) > limit:
                    print(f"达到上限 {args.max_mb}MB，停止。总 docs={n_docs}, 保留={n_kept}")
                    return
                f.write(line)
                written += len(line.encode("utf-8"))
                n_kept += 1
    print(f"完成：docs={n_docs}, 保留={n_kept}, 输出={written/1e6:.1f}MB -> {out}")


if __name__ == "__main__":
    main()
