import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_lightweight_encoders_geo as tle


def test_lightweight_encoders_construct_adapt_and_onnx(tmp_path):
    g = torch.randn(1, 6)
    for enc, spec in tle.ENCODER_SPECS.items():
        sz = spec['size']
        x = torch.randn(1, 3, sz, sz)
        m11 = tle.LightweightEncoderGeo(enc, 11, pretrained=False, image_size=sz).eval()
        with torch.no_grad():
            out11 = m11(x, g)
        assert out11.shape == (1, 11)
        m5 = tle.adapt_model(enc, m11.state_dict(), image_size=sz).eval()
        with torch.no_grad():
            out5 = m5(x, g)
        assert out5.shape == (1, 5)
        stats = tle.export_onnx_and_benchmark(m5, sz, tmp_path / f'{enc}.onnx', threads=1)
        assert stats['onnx_max_abs_diff'] < 1e-4
        assert stats['onnx_mib'] > 0
