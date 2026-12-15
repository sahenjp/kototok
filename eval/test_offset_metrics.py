"""Offline source-offset and byte-boundary regression tests."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import boundary_holdout as metrics


class OffsetMetricsTests(unittest.TestCase):
    def test_hf_repeated_fallback_and_empty_markers(self):
        tok = Mock()
        tok.encode.return_value.offsets = [
            (0, 0), (0, 1), (1, 2), (1, 2), (1, 2), (2, 3), (0, 0)
        ]
        module = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: tok))
        with patch.dict(sys.modules, tokenizers=module):
            lens = metrics.hf_lens(Path("fake"))
        self.assertEqual(lens("A猫🙂"), [1, 3, 4])
        tok.encode.assert_called_once_with("A猫🙂", add_special_tokens=False)

    def test_sentencepiece_uses_source_spans(self):
        for raw, spans in [
            (False, [(0, 0), (0, 1), (1, 1), (1, 2), (2, 3)]),
            (True, [(0, 0), (0, 3), (3, 3), (3, 7), (7, 8)]),
        ]:
            with self.subTest(raw=raw):
                pieces = [SimpleNamespace(begin=a, end=b) for a, b in spans]
                proc = SimpleNamespace(encode=Mock(return_value=SimpleNamespace(pieces=pieces)))
                if raw:
                    proc.EncodeAsProto = Mock()
                module = SimpleNamespace(SentencePieceProcessor=lambda **kwargs: proc)
                with patch.dict(sys.modules, sentencepiece=module):
                    lens = metrics.sp_lens(Path("fake"))
                self.assertEqual(lens("Ａ🙂!"), [3, 4, 1])
                kwargs = {"return_type": "proto"} if raw else {"out_type": "immutable_proto"}
                proc.encode.assert_called_once_with("Ａ🙂!", **kwargs)

    def test_overlap_chains_and_combining_marks(self):
        spans = [(0, 2), (1, 2), (1, 3), (3, 4)]
        self.assertEqual(metrics._source_lens("か\u3099猫a", spans), [9, 1])
        self.assertEqual(metrics._source_lens("", [(0, 0)]), [])

    def test_incomplete_or_invalid_offsets_fail(self):
        for spans in [
            [], [(1, 3)], [(0, 1), (2, 3)], [(0, 2)], [(0, 4)],
            [(-1, 0), (0, 3)], [(0, 3), (2, 1)], [(0, 2), (1, 3), (0, 1)],
        ]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                metrics._source_lens("猫 a", spans)
        with self.assertRaises(ValueError):
            metrics._source_lens("猫", [(0, 1), (1, 3)], byte_offsets=True)

    def test_native_byte_splits_remain_predictions(self):
        row = {
            "text": "猫は",
            "byte_spans": [[0, 3], [3, 6]],
            "okurigana_words": [{"byte_span": [0, 3]}],
            "noun_particles": [{"boundary_byte": 3}],
        }
        result = metrics.boundary_metrics([row], lambda _: [1, 1, 1, 3])
        self.assertEqual(result, {
            "precision": 0.3333, "recall": 1.0, "f1": 0.5,
            "okurigana_integrity_pct": 0.0, "noun_particle_overmerge_pct": 0.0,
        })
        projected = metrics.boundary_metrics(
            [row], lambda text: metrics._source_lens(text, [(0, 1)] * 3 + [(1, 2)])
        )
        self.assertEqual(projected["f1"], 1.0)
        self.assertEqual(projected["okurigana_integrity_pct"], 100.0)

    def test_native_lineup_does_not_load_comparison_tools(self):
        with patch.object(metrics, "kt_lens", return_value=lambda _: [3]):
            lineup = metrics.build_lineup(Path("fake"))
        self.assertEqual([label for label, _ in lineup], [m[0] for m in metrics.KOTOTOK_MODELS])
