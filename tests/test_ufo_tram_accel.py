"""Prove the online ViMo window cache consumes each independent crop once."""

import torch
from torch import nn

from robojudo.video.tram_accel import WINDOW, _RollingBackbone


class CropEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoding_calls = []

    def forward(self, crops):
        assert len(crops) == 1  # bounded batch size, including first window
        self.encoding_calls.append(crops.flatten()[0].item())
        return crops.square() + 3 * crops


def test_rolling_backbone_primes_startup_and_only_infers_the_new_crop():
    images = torch.arange(19, dtype=torch.float32).reshape(-1, 1, 1, 1)
    encoder = CropEncoder()
    cache = _RollingBackbone(encoder).eval()
    for image in images[: WINDOW - 1].split(1):
        cache.prime(image)
    assert encoder.encoding_calls == list(range(15))
    for start in range(4):
        window = images[start : start + WINDOW]
        torch.testing.assert_close(cache(window), window.square() + 3 * window)
    assert encoder.encoding_calls == list(range(19))


def test_rolling_backbone_never_carries_an_old_track_crop_after_reset():
    encoder = CropEncoder()
    cache = _RollingBackbone(encoder).eval()
    cache.prime(torch.ones(1, 1, 1, 1))
    cache.reset()
    window = torch.arange(20, 36, dtype=torch.float32).reshape(-1, 1, 1, 1)
    torch.testing.assert_close(cache(window), window.square() + 3 * window)
    cache.reset()
    torch.testing.assert_close(cache(window + 1), (window + 1).square() + 3 * (window + 1))
    assert encoder.encoding_calls == [1] + list(range(20, 36)) + list(range(21, 37))
