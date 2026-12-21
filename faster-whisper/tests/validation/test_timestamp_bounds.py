from types import SimpleNamespace

import pytest

from faster_whisper import WhisperModel


TIMESTAMP_BEGIN = 50364


@pytest.mark.parametrize(
    ("tokens", "expected_duration", "seek_frames"),
    [
        pytest.param([50364, 42, 51864], 6.01, 601, id="padded-tail"),
        pytest.param([50364, 42, 50764, 50764, 43, 51864], 6.01, 601, id="outside-segment"),
        pytest.param([50364, 50364, 43], None, 601, id="stalled-seek"),
        pytest.param([50364, 42, 51864, 51864, 43], 6.01, 601, id="overshooting-seek"),
        pytest.param([50364, 42, 50484, 50484, 43], 2.4, 240, id="valid-partial-seek"),
    ],
)
def test_timestamp_bounds(tokens, expected_duration, seek_frames):
    window_start = 30.0
    window_start_seek = 3000
    model = SimpleNamespace(time_precision=0.02, input_stride=2)
    tokenizer = SimpleNamespace(timestamp_begin=TIMESTAMP_BEGIN)
    segments, seek, _ = WhisperModel._split_segments_by_timestamps(
        model, tokenizer, tokens, window_start, 601, 6.01, window_start_seek
    )

    assert seek == window_start_seek + seek_frames
    if expected_duration is None:
        assert segments == []
    else:
        segment, = segments
        assert segment["start"] == window_start
        assert segment["end"] == pytest.approx(window_start + expected_duration)
        assert 42 in segment["tokens"]
        assert 43 not in segment["tokens"]
