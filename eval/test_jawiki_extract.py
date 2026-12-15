import bz2
import tempfile
import unittest
from pathlib import Path

import jawiki_extract


PROSE = "日本語の文章を自然な段落のまま抽出できることを確認します。" * 16


class JawikiExtractTest(unittest.TestCase):
    def extract(self, pages):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "dump.xml.bz2"
            dst = Path(directory) / "out.txt"
            xml = f'<mediawiki xmlns="urn:wiki">{pages}</mediawiki>'
            src.write_bytes(bz2.compress(xml.encode()))
            jawiki_extract.extract(src, dst)
            return dst.read_bytes().decode()

    def test_escaped_references_and_paragraphs(self):
        first = "明治時代の鉄道について当時の新聞記事をもとに解説します。"
        second = "資料には研究会A&Bの名称と文字列&amp;が記載されています。"
        pages = f"""<page><ns>0</ns><revision>
<text xml:space="preserve">{first}&lt;ref name="史料"&gt;当時の資料
{PROSE}&lt;/ref&gt;
資料には研究会A&amp;Bの名称と文字列&amp;amp;が記載されています。
{PROSE}</text>
</revision></page>"""
        self.assertEqual(self.extract(pages), f"{first}\n{second}\n{PROSE}\n\n")

    def test_self_closing_reference_preserves_intervening_prose(self):
        text = '<ref name="再掲" />' + PROSE + "<REF>出典</REF>"
        self.assertEqual(jawiki_extract.clean(text), PROSE)

    def test_empty_text_namespace_and_document_separation(self):
        article = f"<page><ns>0</ns><revision><text>{PROSE}</text></revision></page>"
        pages = f"""<page><ns>0</ns><revision>
<text bytes="0" />
<comment>{PROSE}</comment>
</revision></page>
<page><ns>1</ns><revision><text>{PROSE}</text></revision></page>
{article}{article}"""
        self.assertEqual(self.extract(pages), (PROSE + "\n\n") * 2)
