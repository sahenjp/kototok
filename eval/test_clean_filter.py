import tempfile
import unittest
from pathlib import Path

from clean_filter import filter_corpus


class CleanFilterTests(unittest.TestCase):
    def test_normalized_rows_and_mixed_endings(self):
        with tempfile.TemporaryDirectory() as root:
            block, src, dst = (Path(root) / n for n in ("block", "src", "dst"))
            block.write_bytes("café text\n日本 語\n".encode())
            src.write_bytes("a\rcafe\u0301\ttext\r\nb\r\n日本　語\r\n\nlast".encode())
            filter_corpus(block, src, dst)
            self.assertEqual(dst.read_bytes(), b"a\rb\r\n\nlast")
            with self.assertRaises(FileExistsError):
                filter_corpus(block, src, dst)

    def test_reject_empty_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            block, src, dst = (Path(root) / n for n in ("block", "src", "dst"))
            src.write_bytes(b"x\n\n")
            for data in [b" \n", b"x\n"]:
                block.write_bytes(data)
                with self.assertRaises(ValueError):
                    filter_corpus(block, src, dst)
