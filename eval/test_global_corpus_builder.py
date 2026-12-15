"""Offline tests for the assembled global corpus."""

import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

import global_corpus_builder as builder


def http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"HTTP {status}", response=response)


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ev = self.root / "eval"
        self.train = self.root / "train_slices"
        self.ev.mkdir()
        self.train.mkdir()
        self.out = self.root / "train_global_68.txt"

    def populate(self):
        for domain in builder.domain_names():
            name = domain + ".txt"
            (self.ev / name).write_text(f"held {domain}\n", encoding="utf-8")
            (self.train / name).write_bytes(f"  held {domain}\t\r\nkeep {domain}".encode())

    def test_fallback_count_survives_cached_eval(self):
        lang = "jpn_Jpan"
        balanced = self.root / "balanced"
        with patch.dict(builder.EVAL_BYTES_LANG, {lang: 4}), patch.object(
            builder, "read_parquet_texts",
            side_effect=[http_error(404), (["a\nb", "c"], 2), (["train"], 3),
                         (["other"], 3), (["newer"], 1)],
        ) as read:
            builder.fetch_fineweb2_lang(lang, self.ev, self.train, {lang: 5})
            self.assertIn(builder.FINEWEB2_REVISION, read.call_args_list[0].args[0])
            builder.fetch_fineweb2_lang(lang, self.ev, balanced, {lang: 5})
            self.assertEqual(read.call_args.kwargs["skip_docs"], 2)
            # A replaced evaluation file must invalidate stale provenance.
            (self.ev / "jpn_Jpan.txt").write_bytes(b"changed\n")
            builder.fetch_fineweb2_lang(lang, self.ev, self.root / "other", {lang: 5})
            self.assertEqual(read.call_args.kwargs["skip_docs"], 0)

    def test_test_shard_fallback_only_for_http_404(self):
        lang = "jpn_Jpan"
        for exc in [http_error(500), OSError("offline")]:
            with self.subTest(exc=exc), patch.dict(builder.EVAL_BYTES_LANG, {lang: 4}), patch.object(
                builder, "read_parquet_texts", side_effect=exc
            ) as read:
                with self.assertRaises(type(exc)):
                    builder.fetch_fineweb2_lang(lang, self.ev, self.train, {lang: 5})
                self.assertEqual(read.call_count, 1)
                self.assertFalse((self.ev / f"{lang}.split.json").exists())

    def test_cache_hit_makes_no_network(self):
        lang = "jpn_Jpan"
        (self.ev / f"{lang}.txt").write_bytes(b"12345")
        (self.train / f"{lang}.txt").write_bytes(b"12345")
        with patch.dict(builder.EVAL_BYTES_LANG, {lang: 4}), patch.object(
            builder, "read_parquet_texts", side_effect=AssertionError("network used")
        ) as read:
            msg = builder.fetch_fineweb2_lang(lang, self.ev, self.train, {lang: 5})
            self.assertTrue(msg.startswith("cached "))
            read.assert_not_called()

    def test_chinese_topup_uses_first_unread_shard(self):
        lang = "cmn_Hani"
        (self.ev / f"{lang}.txt").write_text("eval\n", encoding="utf-8")
        simp0 = "这" + "a" * 7
        trad1 = "這" + "a" * 7
        simp2 = "这" + "b" * 7
        with patch.dict(builder.EVAL_BYTES_LANG, {lang: 1}), patch.object(
            builder, "CMN_BALANCED_MIN_BYTES", 10
        ), patch.object(builder, "CMN_TRADITIONAL_CAP_BYTES", 0), patch.object(
            builder, "read_parquet_texts",
            side_effect=[([simp0], 1), ([trad1], 1), ([simp2], 1)],
        ) as read:
            builder.fetch_fineweb2_lang(lang, self.ev, self.train, {lang: 20})
        urls = [call.args[0] for call in read.call_args_list]
        self.assertEqual(len(urls), 3)
        self.assertTrue(urls[0].endswith("/train/000_00000.parquet"))
        self.assertTrue(urls[1].endswith("/train/000_00001.parquet"))
        self.assertTrue(urls[2].endswith("/train/000_00002.parquet"))
        self.assertEqual(len(urls), len(set(urls)))

    def test_hf_datasets_are_pinned_to_verified_revisions(self):
        source = inspect.getsource(builder)
        self.assertNotIn("/resolve/main/", source)
        for name in [
            "FINEWEB2_REVISION",
            "FINEWEB_EDU_REVISION",
            "FINEMATH_REVISION",
            "THE_STACK_SMOL_XL_REVISION",
        ]:
            revision = getattr(builder, name)
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
            self.assertIn(f"resolve/{{{name}}}", source)

    def test_exclusion_keys_use_nfc_and_collapsed_whitespace(self):
        self.populate()
        held = "café compare   value"
        variant_line = "  cafe\u0301\tcompare value\t"
        self.assertEqual(builder.exclusion_key(held), builder.exclusion_key(variant_line))
        (self.ev / "Mathematics.txt").write_text(held + "\n", encoding="utf-8")
        (self.train / "Mathematics.txt").write_bytes((variant_line + "\r\nkeep Mathematics").encode())
        wiki = self.root / "wiki"
        wiki.write_text("cafe\u0301 compare     value\nwiki\n", encoding="utf-8")
        builder.assemble_train_corpus(self.train, self.out, wiki)
        text = self.out.read_text(encoding="utf-8")
        self.assertNotIn("compare", text)
        self.assertIn("keep Mathematics", text)
        self.assertIn("wiki\n", text)

    def test_missing_jawiki_requires_explicit_disable(self):
        self.populate()
        self.out.write_bytes(b"previous")
        with self.assertRaises(FileNotFoundError):
            builder.assemble_train_corpus(self.train, self.out, self.root / "missing-wiki")
        self.assertEqual(self.out.read_bytes(), b"previous")
        builder.assemble_train_corpus(self.train, self.out, None)
        self.assertIn("keep Mathematics", self.out.read_text(encoding="utf-8"))

    def test_old_cache_all_domains_and_jawiki(self):
        self.populate()
        self.assertEqual(len(builder.domain_names()), 68)
        wiki = self.root / "wiki"
        wiki.write_bytes(b"held jpn_Jpan\nheld Mathematics\nwiki\n")
        with (self.train / "Code-Python.txt").open("ab") as stream:
            stream.write(b"\nheld English-Edu\n")
        (self.train / "extra.txt").write_bytes(b"unexpected\n")
        size = builder.assemble_train_corpus(self.train, self.out, wiki)
        expected = [f"keep {name}" for name in sorted(builder.domain_names())] + ["wiki"]
        self.assertEqual(self.out.read_text().splitlines(), expected)
        self.assertEqual(size, self.out.stat().st_size)

    def test_balanced_cached_cli(self):
        self.populate()
        with patch.object(builder, "LANGS_57", ["jpn_Jpan"]), patch.object(
            builder, "CODE_9", [("Code-Python", "python", 1, 1)]
        ), patch.dict(builder.EVAL_BYTES_LANG, {"jpn_Jpan": 1}), patch.dict(
            builder.BALANCED_TRAIN_BYTES_LANG, {"jpn_Jpan": 32}
        ), patch.object(builder, "MATH_TRAIN_BYTES", 1), patch.object(
            builder, "ENGLISH_TRAIN_BYTES", 1
        ), patch("sys.argv", ["builder", "--out-dir", str(self.root), "--balanced", "--no-jawiki"]):
            builder.main()
            output = self.root / "train_global_68_balanced.txt"
            self.assertEqual(output.read_text().splitlines(),
                             [f"keep {name}" for name in sorted(builder.domain_names())])
            for name in builder.domain_names():
                src = self.train / f"{name}.txt"
                self.assertTrue(os.path.samefile(src, self.root / "train_slices_balanced" / src.name))
                self.assertEqual(src.read_bytes(), f"  held {name}\t\r\nkeep {name}".encode())

    def test_missing_empty_or_all_filtered_preserves_output(self):
        self.populate()
        self.out.write_bytes(b"previous")
        for directory, data in [(self.ev, None), (self.train, None), (self.ev, b" \n"),
                                (self.train, b""), (self.train, b"held Mathematics\n")]:
            path = directory / "Mathematics.txt"
            original = path.read_bytes()
            with self.subTest(directory=directory, data=data):
                if data is None:
                    path.rename(self.root / "saved")
                else:
                    path.write_bytes(data)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    builder.assemble_train_corpus(self.train, self.out, None)
                self.assertEqual(self.out.read_bytes(), b"previous")
                path.write_bytes(original)

    def test_byte_cap_never_creates_partial_rows(self):
        self.populate()
        (self.train / "jpn_Jpan.txt").write_text("ok\n日本\n", encoding="utf-8")
        builder.assemble_train_corpus(self.train, self.out, None, max_bytes_map={"jpn_Jpan": 5})
        self.assertIn("ok\n", self.out.read_text())
        with self.assertRaisesRegex(ValueError, "jpn_Jpan"):
            builder.assemble_train_corpus(self.train, self.out, None, max_bytes_map={"jpn_Jpan": 1})
