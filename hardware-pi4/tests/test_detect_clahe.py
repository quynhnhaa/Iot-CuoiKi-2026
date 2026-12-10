import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect_clahe import enhance  # noqa: E402


def test_dim_pill_stands_out_more_and_shape_is_kept():
    image = np.full((1, 3, 640, 640), .08, np.float32)
    image[:, :, 100:160, 200:260] = .2
    out = enhance(image)
    assert out.shape == image.shape and out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1
    contrast = lambda t: t[0, 0, 110:150, 210:250].mean() - t[0, 0, 110:150, 280:320].mean()
    assert contrast(out) > contrast(image)
