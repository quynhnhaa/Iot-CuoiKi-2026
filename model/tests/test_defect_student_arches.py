import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_defect_student as tds


def test_build_student_new_arches_forward_and_onnx(tmp_path):
    x = torch.randn(1, 3, 224, 224)
    for arch in ('mobilenetv4_conv_small', 'mobilenetv4_conv_medium', 'convnext_atto', 'convnext_femto', 'convnext_nano', 'resnet34d', 'efficientnet_b0'):
        model = tds.build_student(arch, pretrained=False).eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 2)
        onnx_path = tmp_path / f'{arch}.onnx'
        torch.onnx.export(
            model,
            x,
            str(onnx_path),
            input_names=['image'],
            output_names=['logits'],
            opset_version=17,
            dynamo=False,
        )
        assert onnx_path.exists() and onnx_path.stat().st_size > 0
