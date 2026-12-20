import json
import tempfile
import unittest
from pathlib import Path

from scripts.batch_extract_features import FEATURE_FILES, expected_samples, valid_complete_receipt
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


if __name__ == '__main__':
    unittest.main()
