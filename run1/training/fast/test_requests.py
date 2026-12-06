"""The shared file hash (the candidate-request selection it used to sit beside was removed with
train.py --request-candidates on 25 Nov 2026: plan of record code.request_candidates_removed)."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from training.fast import requests as request_module
from training.fast.requests import file_sha256


class FileDigest(unittest.TestCase):
    def test_same_digest_with_and_without_file_digest(self):
        # Use the native implementation on 3.11+, or its API stand-in on 3.9/3.10.
        implementation = getattr(hashlib, 'file_digest',
                                 lambda handle, name: hashlib.new(name, handle.read()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'file.bin'
            for payload in (b'', bytes(range(256)) * 257 + b'partial final chunk'):
                with self.subTest(size=len(payload)):
                    path.write_bytes(payload)
                    native = Mock(side_effect=implementation)
                    with patch.object(request_module, 'hashlib',
                                      SimpleNamespace(sha256=hashlib.sha256, file_digest=native)):
                        actual = file_sha256(path)
                    native.assert_called_once()
                    self.assertEqual(native.call_args.args[1], 'sha256')
                    # This replacement really has no file_digest attribute.
                    with patch.object(request_module, 'hashlib', SimpleNamespace(sha256=hashlib.sha256)):
                        fallback = file_sha256(path)
                    self.assertEqual(actual, hashlib.sha256(payload).hexdigest())
                    self.assertEqual(fallback, actual)

    def test_the_candidate_selection_is_gone(self):
        for name in ('select_request', 'load_requests', 'validate_weights', 'SELECTION_VERSION'):
            self.assertFalse(hasattr(request_module, name), name)


if __name__ == '__main__':
    unittest.main()
