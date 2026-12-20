import json
import tempfile
import unittest
from pathlib import Path

from scripts.batch_extract_features import (CLOCK_PAD_SAMPLES, FEATURE_FILES, align_decoded_wave,
                                            expected_samples, valid_complete_receipt)
from beatfcn.audio.mert2 import REVISION


def make_receipt(root, sha, decoded=24000):
    folder = Path(root) / 'features' / sha
    folder.mkdir(parents=True)
    files = {}
    for index, name in enumerate(sorted(FEATURE_FILES)):
        body = b'x' * (index + 1)
        (folder / name).write_bytes(body)
        files[name] = {'bytes': len(body), 'sha256': '0' * 64}
    receipt = {
        'complete': True,
        'audio_sha256': sha,
        'decoded_samples': decoded,
        'frames': (decoded + 959) // 960,
        'metadata': {'real_samples': decoded, 'revision': REVISION},
        'files': files,
    }
    (folder / 'receipt.json').write_text(json.dumps(receipt))
    return folder


class BatchExtractReceiptTests(unittest.TestCase):
    def test_accepts_complete_receipt_and_rejects_missing_or_truncated_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = 'a' * 64
            folder = make_receipt(tmp, sha)
            self.assertTrue(valid_complete_receipt(tmp, sha, expected_samples(1_000_000)))
            (folder / 'L12.npy').write_bytes(b'')
            self.assertFalse(valid_complete_receipt(tmp, sha, expected_samples(1_000_000)))

    def test_rejects_stale_audio_or_wrong_sample_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = 'b' * 64
            make_receipt(tmp, sha, decoded=24000)
            self.assertFalse(valid_complete_receipt(tmp, 'c' * 64))
            self.assertFalse(valid_complete_receipt(tmp, sha, expected_sample_count=24001))

    def test_rejects_malformed_or_incomplete_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = 'd' * 64
            folder = make_receipt(tmp, sha)
            receipt_path = folder / 'receipt.json'
            receipt = json.loads(receipt_path.read_text())
            receipt['complete'] = False
            receipt_path.write_text(json.dumps(receipt))
            self.assertFalse(valid_complete_receipt(tmp, sha))
            receipt_path.write_text('{not json')
            self.assertFalse(valid_complete_receipt(tmp, sha))

    def test_rejects_receipt_from_stale_mert_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = 'e' * 64
            folder = make_receipt(tmp, sha)
            receipt_path = folder / 'receipt.json'
            receipt = json.loads(receipt_path.read_text())
            receipt['metadata']['revision'] = '0' * 40
            receipt_path.write_text(json.dumps(receipt))
            self.assertFalse(valid_complete_receipt(tmp, sha))

    def test_aligns_real_rounded_tape_duration_and_rejects_bad_short_decode(self):
        import numpy as np
        # Real stage01 song phira:61772: audio_sec=190.2248 -> duration_us=190224800;
        # expected_samples gives 4565396 while ffmpeg decodes 4565394 samples.
        duration_us = 190_224_800
        expected = expected_samples(duration_us)
        self.assertEqual(expected, 4_565_396)
        wave = np.zeros(4_565_394, dtype=np.float32)
        aligned, info = align_decoded_wave(wave, expected)
        self.assertIsNotNone(aligned)
        self.assertEqual(len(aligned), expected)
        self.assertEqual(info, {'decoded': 4_565_394, 'expected': 4_565_396, 'padded': 2})
        # Two samples is the 4-decimal rounding bound; anything larger is a bad decode.
        short, short_info = align_decoded_wave(np.zeros(expected - CLOCK_PAD_SAMPLES - 1, np.float32), expected)
        self.assertIsNone(short)
        self.assertEqual(short_info['res'], 'short_decode')
        long = np.ones(expected + 1, np.float32)
        trimmed, trim_info = align_decoded_wave(long, expected)
        self.assertEqual(len(trimmed), expected)
        self.assertEqual(trim_info['truncated'], 1)


if __name__ == '__main__':
    unittest.main()
