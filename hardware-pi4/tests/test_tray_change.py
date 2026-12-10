import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tray_change import largest_changed_blob, pill_change_limit, use_pill_sized_changes  # noqa: E402

PILL = {"bbox": [500, 500, 69, 68]}          # viên tròn trên khung 1080x1080
LIMIT = pill_change_limit([PILL], (1080, 1080), (160, 120))


def tray(pills=((40, 40), (90, 70))):
    img = np.full((120, 160), 60, np.uint8)
    for x, y in pills:
        cv2.ellipse(img, (x, y), (5, 4), 0, 0, 360, 220, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def blob(a, b):
    return largest_changed_blob(a, b, 25)


def test_limit_follows_smallest_pill():
    assert 30 <= LIMIT < 69 * 68 * 160 / 1080 * 120 / 1080


def test_scattered_noise_is_ignored():
    rng = np.random.default_rng(0)
    noisy = tray()
    ys, xs = rng.integers(0, 120, 200), rng.integers(0, 160, 200)
    noisy[ys, xs] = 255                       # hơn xa 19 điểm của ngưỡng cũ
    assert blob(noisy, tray()) < LIMIT


def test_small_shake_is_ignored():
    shaken = np.roll(tray(), 1, axis=1)
    assert blob(shaken, tray()) < LIMIT


def test_new_pill_is_detected():
    assert blob(tray(((40, 40), (90, 70), (120, 30))), tray()) >= LIMIT


def test_removed_pill_is_detected():
    assert blob(tray(((40, 40),)), tray()) >= LIMIT


class FakeGate:
    pixel_threshold = 25


def test_gate_stays_still_under_noise_and_resets_for_new_pill():
    gate = use_pill_sized_changes(FakeGate(), lambda: LIMIT)
    noisy = tray()
    noisy[::12, ::12] = 255
    assert gate.changed_fraction(noisy, tray()) == 0.0
    assert gate.changed_fraction(tray(((40, 40), (90, 70), (120, 30))), tray()) == 1.0
