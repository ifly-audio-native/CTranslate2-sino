"""Exercise the real audio cleanup policy without PyAV, model files or a device."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, patch


class AudioCleanupTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "faster-whisper/faster_whisper/audio.py"
        spec = importlib.util.spec_from_file_location("ct2_audio_test", path)
        self.audio = importlib.util.module_from_spec(spec)
        av = Mock(__version__="19.0.0")
        with patch.dict(sys.modules, {"av": av, "numpy": Mock()}):
            spec.loader.exec_module(self.audio)
        # Never replace the process-wide gc.collect function.
        self.audio.gc = Mock()

    def test_periodic_full_collection_is_thread_local(self):
        for _ in range(31):
            self.audio._collect_after_decode()
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(self.audio._collect_after_decode).result()
        self.audio._collect_after_decode()
        self.audio._collect_after_decode()
        self.assertEqual(self.audio.gc.collect.call_args_list, [call(0)] * 32 + [call(2), call(0)])

    def test_decode_defaults_to_young_generation_and_allows_opt_out(self):
        # Stop after cleanup and before the conversion of the fake audio.
        class AfterCleanup(Exception):
            pass

        self.audio.av.open = Mock(return_value=nullcontext(Mock()))
        self.audio._resample_frames = Mock(return_value=[])
        self.audio.np.frombuffer.side_effect = AfterCleanup
        with patch.dict(os.environ):
            os.environ.pop("CT2_BATCH_GC", None)
            with self.assertRaises(AfterCleanup):
                self.audio.decode_audio("fixture")
            for value in ("0", " false ", "OFF", "no"):
                os.environ["CT2_BATCH_GC"] = value
                with self.assertRaises(AfterCleanup):
                    self.audio.decode_audio("fixture")
        self.assertEqual(self.audio.gc.collect.call_args_list, [call(0)] + [call()] * 4)
