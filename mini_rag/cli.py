"""Command line: build an index from a folder and ask questions against it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .index import TfidfIndex

SUPPORTED = {".txt", ".md", ".rst"}


def cmd_index(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.exists():
        print(f"المسار مش موجود: {folder}", file=sys.stderr)
        return 2
    index = TfidfIndex()
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        print("مفيش ملفات نصية في المسار ده.", file=sys.stderr)
        return 2
    for path in files:
        index.add_file(path)
    index.build()
    index.save(args.out)
    print(f"اتعمل فهرس لـ {len(files)} ملف و{len(index.passages)} مقطع → {args.out}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index = TfidfIndex.load(args.index)
    hits = index.search(args.question, k=args.k)
    if not hits:
        print("مفيش حاجة في الملفات ليها علاقة بالسؤال.")
        return 1
    for position, hit in enumerate(hits, start=1):
        print(f"[{position}] {Path(hit.source).name}:{hit.start_line}  (درجة {hit.score})")
        print(f"    {hit.text[:400]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mini-rag", description="استرجاع نصوص محلي بـ TF-IDF")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="ابني فهرس من فولدر")
    p_index.add_argument("folder")
    p_index.add_argument("--out", default="index.json")
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="اسأل على الفهرس")
    p_ask.add_argument("question")
    p_ask.add_argument("--index", default="index.json")
    p_ask.add_argument("--k", type=int, default=3)
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
