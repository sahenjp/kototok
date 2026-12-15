"""Offline provenance regression tests for clean benchmark scoring."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import global_boundary_bench as boundary_bench
import word_bench


class ByteTokenizer:
    def __init__(self):
        self.text = ""

    def encode_with_offsets(self, text):
        self.text = text
        raw = text.encode("utf-8")
        return [(index, index, index + 1) for index in range(len(raw))]

    def encode(self, text):
        self.text = text
        return list(range(len(text.encode("utf-8"))))

    def decode(self, _ids):
        return self.text


class CleanProvenanceTests(unittest.TestCase):
    def test_domain_counts_and_hashes_use_unmodified_crlf_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = "alpha\r\n猫\r\nomega\n".encode("utf-8")
            (root / "Code-Test.txt").write_bytes(data)

            result = boundary_bench.check_domains(
                ByteTokenizer(), ByteTokenizer(), ByteTokenizer(), root
            )

        entry = result["Code-Test"]
        self.assertEqual(entry["bytes"], len(data))
        self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(entry["base_tokens"], len(data))
        self.assertEqual(entry["strict_tokens"], len(data))

    def test_excluded_input_provenance_is_raw_hash_and_basename_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "excluded.txt"
            path.parent.mkdir()
            data = b"secret training row\r\n"
            path.write_bytes(data)

            entry = boundary_bench.input_provenance(path)

        self.assertEqual(entry, {
            "name": "excluded.txt",
            "sha256": hashlib.sha256(data).hexdigest(),
        })
        self.assertNotIn("/", entry["name"])
        self.assertFalse(Path(entry["name"]).is_absolute())

    def test_icu_provenance_records_soname_without_directory(self):
        with patch.object(
            word_bench.ctypes.util, "find_library", return_value="/usr/lib/libicuuc.so.78"
        ):
            self.assertEqual(word_bench.icu_soname(), "libicuuc.so.78")
        with patch.object(word_bench.ctypes.util, "find_library", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "libicuuc"):
                word_bench.icu_soname()


if __name__ == "__main__":
    unittest.main()
