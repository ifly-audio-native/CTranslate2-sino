from types import SimpleNamespace

import numpy as np
import pytest

from faster_whisper import WhisperModel


@pytest.mark.parametrize(
    ("device", "indices", "to_cpu"),
    [
        ("cuda", [0], False),
        ("cuda", [0, 1], True),
        ("ascend", [0], False),
        ("ascend", [0, 1], True),
        ("cpu", [0, 1], False),
    ],
)
def test_encoder_output_placement(device, indices, to_cpu):
    def encode(features, *, to_cpu):
        return tuple(features.shape), to_cpu

    model = SimpleNamespace(
        model=SimpleNamespace(device=device, device_index=indices, encode=encode)
    )
    features = np.zeros((80, 3000), dtype=np.float32)

    assert WhisperModel.encode(model, features) == ((1, 80, 3000), to_cpu)
