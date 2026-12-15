#!/usr/bin/env python3
"""Extract clean Japanese prose from a jawiki pages-articles bz2 dump.

Streams the XML, keeps ns=0 pages, strips wikitext markup, and writes
paragraph-joined plain text. Cheap regex-based cleaning is fine for a
tokenizer training corpus (we only need natural-frequency Japanese).

Usage: python3 jawiki_extract.py /tmp/jawiki_p1.bz2 /tmp/jawiki_p1.txt
"""
import bz2
import re
import sys
import xml.etree.ElementTree as ET

RE_TAG = re.compile(r"<[^>]+>")
RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_REF = re.compile(r"<ref\b[^>]*?(?:/>|>.*?</ref\s*>)", re.I | re.S)
RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
RE_HEADING = re.compile(r"^=+(.+?)=+\s*$", re.M)
RE_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
RE_FILE = re.compile(r"\[\[(?:ファイル|File|Image|画像|Category|カテゴリ)[^\]]*\]\]")
RE_EXTLINK = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
RE_URL = re.compile(r"https?://\S+")
RE_LIST = re.compile(r"^[*#:;]+\s*", re.M)
RE_QUOTE = re.compile(r"'{2,}")
RE_JA = re.compile(r"[぀-ヿ一-鿿]")


def clean(text: str) -> str:
    text = RE_COMMENT.sub(" ", text)
    text = RE_REF.sub(" ", text)
    text = RE_TABLE.sub(" ", text)
    for _ in range(4):
        text = RE_TEMPLATE.sub(" ", text)
    text = RE_FILE.sub(" ", text)
    text = RE_TAG.sub(" ", text)
    text = RE_EXTLINK.sub(r"\1", text)
    text = RE_URL.sub(" ", text)
    text = RE_LINK.sub(r"\1", text)
    text = RE_HEADING.sub(r"\n\1\n", text)
    text = RE_LIST.sub("", text)
    text = RE_QUOTE.sub("", text)
    lines = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if len(ln) < 20:
            continue
        ja = len(RE_JA.findall(ln))
        if ja < max(8, len(ln) // 3):
            continue
        lines.append(ln)
    return "\n".join(lines)


def extract(src, dst) -> None:
    n_docs = n_bytes = 0
    with bz2.open(src, "rb") as source, open(dst, "w", encoding="utf-8") as out:
        # XML parsing decodes entities once and preserves wikitext line breaks.
        events = ET.iterparse(source, events=("start", "end"))
        _, root = next(events)
        for event, page in events:
            if event != "end" or page.tag.rsplit("}", 1)[-1] != "page":
                continue
            if page is not root:
                root.remove(page)
            if page.findtext("{*}ns") != "0":
                continue
            body = clean("\n".join(node.text or "" for node in page.iterfind(".//{*}text")))
            if len(body) < 400:
                continue
            out.write(body + "\n\n")
            n_docs += 1
            n_bytes += len(body.encode())
            if n_docs % 10000 == 0:
                print(f"[extract] {n_docs} docs {n_bytes / 1e6:.0f}MB",
                      file=sys.stderr, flush=True)
    print(f"[done] {dst} {n_docs} docs {n_bytes / 1e6:.1f}MB", file=sys.stderr)


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])
