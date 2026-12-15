import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import realdata_builder as rdb


class FilterCorpusLinesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    @staticmethod
    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_golden_jsonl_text_and_raw_json_lines_are_filtered(self):
        gold_text = "私は猫を見た。\n次の行"
        gold_payload = json.dumps(
            {"id": 0, "text": gold_text, "tokens": ["私", "は"]},
            ensure_ascii=False,
        ) + "\n"
        gold = self.write("ja_boundary_gold.jsonl", gold_payload.encode("utf-8"))
        train = self.write(
            "train.txt",
            (
                "導入\n"
                "私は猫を見た。\n"
                "次の行\n"
                + gold_payload.rstrip("\n")
                + "\n保持する文\n"
            ).encode("utf-8"),
        )
        before_train = self.sha256(train)
        before_gold = self.sha256(gold)
        out = self.root / "train.filtered.txt"

        stats = rdb.filter_corpus_lines(train, out, [gold])

        self.assertEqual(out.read_bytes(), "導入\n保持する文\n".encode("utf-8"))
        self.assertEqual(stats["filtered_lines"], 3)
        self.assertEqual(stats["kept_lines"], 2)
        self.assertEqual(self.sha256(train), before_train)
        self.assertEqual(self.sha256(gold), before_gold)

    def test_empty_input_writes_empty_new_output(self):
        empty = self.write("empty.txt", b"")
        reserved = self.write("reserved.txt", b"secret\n")
        out = self.root / "empty.filtered.txt"

        stats = rdb.filter_corpus_lines(empty, out, [reserved])

        self.assertEqual(out.read_bytes(), b"")
        self.assertEqual(stats["input_lines"], 0)
        self.assertEqual(stats["input_bytes"], 0)
        self.assertEqual(stats["kept_lines"], 0)
        self.assertEqual(stats["filtered_lines"], 0)

    def test_bad_gold_cannot_silently_disable_filtering(self):
        train = self.write("train.txt", b"keep\n")
        for raw in (b"{", b'{"other": 1}'):
            gold = self.write("gold.jsonl", raw)
            out = self.root / "new.txt"
            with self.assertRaises(ValueError):
                rdb.filter_corpus_lines(train, out, gold)
            self.assertFalse(out.exists())

    def test_crlf_and_lf_match_but_retained_line_endings_are_preserved(self):
        reserved = self.write("reserved.txt", b"secret\r\n")
        train = self.write("train.txt", b"secret\nkeep\r\nsecret\r\nfinal")
        out = self.root / "train.filtered.txt"

        stats = rdb.filter_corpus_lines(train, out, [reserved])

        self.assertEqual(out.read_bytes(), b"keep\r\nfinal")
        self.assertEqual(stats["input_lines"], 4)
        self.assertEqual(stats["filtered_lines"], 2)
        self.assertEqual(stats["kept_lines"], 2)

    def test_multiline_mixed_code_filters_exact_nonempty_lines_only(self):
        reserved = self.write(
            "test_mixed.txt",
            b"```python\ndef solve():\n    return 1\n```\n\n",
        )
        train = self.write(
            "train.txt",
            (
                b"# Mixed\n"
                b"\n"
                b"```python\n"
                b"def solve():\n"
                b"    return 1\n"
                b"    return 2\n"
                b"```\n"
                b"print('done')\n"
            ),
        )
        out = self.root / "train.filtered.txt"

        rdb.filter_corpus_lines(train, out, [reserved])

        self.assertEqual(
            out.read_bytes(),
            b"# Mixed\n\n    return 2\nprint('done')\n",
        )

    def test_output_cannot_overlap_input_or_reserved_and_originals_are_protected(self):
        train = self.write("train.txt", b"secret\nkeep\n")
        reserved = self.write("reserved.txt", b"secret\n")
        before_train = self.sha256(train)
        before_reserved = self.sha256(reserved)

        with self.assertRaises(ValueError):
            rdb.filter_corpus_lines(train, train, [reserved])
        with self.assertRaises(ValueError):
            rdb.filter_corpus_lines(train, reserved, [reserved])

        existing = self.write("existing.txt", b"do not replace\n")
        with self.assertRaises(FileExistsError):
            rdb.filter_corpus_lines(train, existing, [reserved])

        self.assertEqual(existing.read_bytes(), b"do not replace\n")
        self.assertEqual(self.sha256(train), before_train)
        self.assertEqual(self.sha256(reserved), before_reserved)

    def test_reserved_memory_budget_is_enforced(self):
        train = self.write("train.txt", b"secret\n")
        reserved = self.write("reserved.txt", b"secret\n")
        out = self.root / "train.filtered.txt"

        with self.assertRaises(ValueError):
            rdb.filter_corpus_lines(train, out, [reserved], max_reserved_bytes=1)

        self.assertFalse(out.exists())
        self.assertEqual(train.read_bytes(), b"secret\n")

    def test_write_train_corpus_filters_before_final_output(self):
        reserved = self.write("reserved.txt", b"secret\n")
        out = self.root / "train_corpus.txt"

        stats = rdb.write_train_corpus(["alpha\nsecret", "beta"], out, [reserved])

        self.assertEqual(out.read_bytes(), b"alpha\n\nbeta\n")
        self.assertEqual(stats["filtered_lines"], 1)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_fixed_split_configuration_is_disjoint(self):
        rdb.validate_split_configuration()
        self.assertTrue(rdb.EN_TRAIN_IDS.isdisjoint(rdb.EN_TEST_IDS))
        self.assertNotIn(
            next(iter(rdb.CODE_TEST_URLS)),
            set(rdb.CODE_URLS) - rdb.CODE_TEST_URLS,
        )
        self.assertNotIn(
            next(iter(rdb.MIXED_TEST_URLS)),
            set(rdb.MIXED_URLS) - rdb.MIXED_TEST_URLS,
        )


if __name__ == "__main__":
    unittest.main()
