"""Checks for research target verification; no hardware routing is exercised."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
from train_reference_pair_verifier import PairVerifier, threshold_zero_false
from evaluate_reference_patches_cpu import prepare, extract


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


class ReferenceVerificationTests(unittest.TestCase):
    def test_pair_order_does_not_change_score(self):
        torch.manual_seed(123)
        model = PairVerifier(16).eval()
        a, b = torch.randn(4, 16), torch.randn(4, 16)
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(a, b), model(b, a)))

    def test_threshold_rejects_ties_and_all_overlap(self):
        self.assertEqual(threshold_zero_false(np.array([.5, .8, .9]), np.array([.8])), .9)
        self.assertIsNone(threshold_zero_false(np.array([.5, .8]), np.array([.8])))

    def test_letterbox_preserves_whole_non_square_roi(self):
        x, valid = prepare(Image.new('RGB', (400, 100), (255, 0, 0)))
        self.assertEqual(tuple(x.shape), (3, 224, 224))
        self.assertEqual(int(valid.sum()), 224 * 56)
        self.assertTrue(bool((valid[:, 84:140] == 1).all()))
        self.assertEqual(int(valid[:, :84].sum()), 0)

    def test_patch_cache_resumes_and_handles_unknown_crop(self):
        class FakeEncoder:
            calls = 0

            def forward_features(self, x):
                self.calls += 1
                return {'x_norm_clstoken': torch.ones(len(x), 384),
                        'x_norm_patchtokens': torch.ones(len(x), 256, 384)}

        with tempfile.TemporaryDirectory(prefix='pill-patch-cache-') as folder:
            path = Path(folder)
            image = path / 'image.png'
            Image.new('RGB', (400, 400), (255, 0, 0)).save(image)
            rows = [{'crop_path': str(image), 'image_path': str(image)},
                    {'image_path': str(image), 'crop_left': '0', 'crop_top': '0',
                     'crop_right': '400', 'crop_bottom': '100'}]
            model = FakeEncoder()
            extract(model, rows[:1], path / 'cache', 1)
            self.assertEqual(model.calls, 1)
            resumed = extract(model, rows, path / 'cache', 1)
            self.assertEqual(model.calls, 2)  # The saved first batch was not rerun.
            full = extract(FakeEncoder(), rows, path / 'full', 1)
            for key in resumed:
                np.testing.assert_array_equal(resumed[key], full[key])
            self.assertLess(resumed['valid'][1].sum(), resumed['valid'][0].sum())

    @unittest.skipUnless(os.environ.get('RUN_REFERENCE_RESUME_TEST') == '1',
                         'Set RUN_REFERENCE_RESUME_TEST=1; requires local feature caches')
    def test_resume_matches_continuous_training(self):
        script = ROOT / 'model/scripts/train_reference_pair_verifier.py'
        with tempfile.TemporaryDirectory(prefix='pill-pair-resume-') as folder:
            full, split = Path(folder) / 'full', Path(folder) / 'split'
            base = [sys.executable, str(script), '--epochs', '2', '--steps-per-epoch', '2',
                    '--batch-size', '64', '--threads', '1', '--skip-evaluation']
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OPENBLAS_NUM_THREADS': '1'}
            for out, extra in [(full, []), (split, ['--stop-after-epoch', '1']),
                               (split, ['--resume'])]:
                subprocess.run(base + ['--out', str(out)] + extra, env=env,
                               check=True, capture_output=True, text=True, cwd=ROOT)
            a, b = [torch.load(p / 'last.pt', weights_only=True, map_location='cpu')
                    for p in (full, split)]
            for key in ('model', 'optimizer', 'scheduler', 'epoch', 'history',
                        'torch_rng', 'numpy_rng'):
                self.assertTrue(equal_tree(a[key], b[key]), key)
            bad = subprocess.run(base + ['--out', str(split), '--resume', '--epochs', '3'],
                                 env=env, capture_output=True, text=True, cwd=ROOT)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('Resume configuration', bad.stderr)


if __name__ == '__main__':
    unittest.main()
