"""Offline regression tests for the public CT2 scripts. No hardware or model downloads."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "release"), str(SCRIPTS / "build"), str(SCRIPTS / "verify")]

import run_platform_tests as runner
import transcribe
import verify_pair
import fetch_assets
import models
import report


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = report.validator()

    def setUp(self):
        self.example = load("docs/testing/integration.example.json")

    def test_reference_and_partial_failure(self):
        self.schema.validate(self.example)
        self.example.update(models=self.example["models"][:2], status="FAIL", error="missing model")
        self.schema.validate(self.example)
        self.schema.validate(dict(suite="env", status="FAIL", error="missing backend", models=[]))

    def test_incomplete_results_cannot_pass(self):
        for bad in [
            {"models": self.example["models"][:-1]},
            {"models": self.example["models"][::-1]},
            {"suite": "env"},
            {"suite": "smoke"},
            {"error": "unexpected"},
            {"status": "FAIL"},
        ]:
            with self.subTest(change=list(bad)):
                self.assertFalse(self.schema.is_valid({**self.example, **bad}))

    def test_wrong_device_and_invalid_tiny_reference(self):
        for bad in [{"device": "mlu"}, {"segments": 0}, {"reference_match": False},
                    {"timestamps": False}, {"compute_type": "int8"}, {"transcript": "private text"}]:
            row = deepcopy(self.example)
            row["models"][0].update(bad)
            self.assertFalse(self.schema.is_valid(row))
        self.example["environment"]["platform"] = "npu"
        self.assertFalse(self.schema.is_valid(self.example))

    def test_real_runner_emits_readable_failure_without_hardware(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "new" / "report.json"
            argv = ["test", "--platform", "mlu", "--output", str(target)]
            with patch.object(sys, "argv", argv), patch.dict(os.environ), redirect_stdout(io.StringIO()):
                with patch.object(runner, "environment", side_effect=RuntimeError("device unavailable")):
                    self.assertEqual(runner.main(), 1)
                record = json.loads(target.read_bytes())
                self.schema.validate(record)
                self.assertEqual(record["status"], "FAIL")
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main()
                self.assertEqual(json.loads(target.read_bytes()), record)


class EntryTests(unittest.TestCase):
    def test_cli(self):
        args = transcribe.build_parser().parse_args(["--model", "tiny", "--audio", "jfk.flac"])
        self.assertEqual((args.device, args.beam_size, args.compute_type), ("cuda", 1, "float16"))
        self.assertFalse(args.flash_attention)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            transcribe.build_parser().parse_args(["--model", "tiny"])

    def test_platform_packages_and_devices(self):
        expected = {
            "ppu": ("cuda", "4.9.3+ppu.1.0.0"), "musa": ("cuda", "4.9.3+musa.1.0.0"),
            "npu": ("ascend", "4.9.3+ascend.1.0.0"), "mlu": ("mlu", "4.9.3+mlu.1.0.0"),
            "dcu": ("cuda", "4.8.3+hygon.1.0.0"), "nvidia": ("cuda", "4.9.3"),
        }
        self.assertEqual(set(expected), set(runner.DEVICES))
        for platform, (device, version) in expected.items():
            with self.subTest(platform=platform):
                ct = SimpleNamespace(__file__=str(ROOT / "dummy" / "__init__.py"),
                                     __version__=version.split("+")[0])
                if device == "cuda":
                    ct.get_cuda_device_count = lambda: 1
                elif device == "mlu":
                    ct.get_mlu_device_count = lambda: 1
                else:
                    ct.get_device_count = lambda name: int(name == "ascend")
                # Patch only the native loader observation. No real device is accessed.
                fake = {"ctranslate2": ct, "faster_whisper": SimpleNamespace(__version__="1.2.1")}
                packages = {"ctranslate2": version, "faster-whisper": "1.2.1+sino.1.0.0"}
                mapped = str((ROOT / "dummy" / "libctranslate2.so.4").resolve())
                with patch.dict(sys.modules, fake), patch.object(runner.metadata, "version", packages.__getitem__), \
                        patch.object(Path, "read_text", return_value=mapped):
                    env = runner.environment(platform)
                    self.assertEqual(env["device"], device)
                    packages["ctranslate2"] = "4.9.3+other.1.0.0"
                    with self.assertRaises(ValueError):
                        runner.environment(platform)

    def test_runner_requires_inputs(self):
        with patch.object(sys, "argv", ["test", "--platform", "npu", "--suite", "smoke"]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main()

    def test_selective_install_and_vendor_notice(self):
        for key, vendor in verify_pair.VENDORS.items():
            pair = verify_pair.filenames(key)
            self.assertIn(f"+{vendor}.", pair[0])
            self.assertTrue(pair[1].startswith("faster_whisper-"))
            self.assertEqual(verify_pair.NOTICE in pair, key == "dcu")
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with self.assertRaises(ValueError):
                verify_pair.verify_pair(folder, "dcu")
            (folder / "SHA256SUMS").write_text("bad\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "v1.0.0"):
                verify_pair.verify_pair(folder, "dcu")

    def test_repository_metadata(self):
        root = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## 支持平台", root)
        self.assertIn("[English](README_EN.md)", root)
        self.assertIn("## Supported platforms", (ROOT / "README_EN.md").read_text(encoding="utf-8"))
        template = yaml.safe_load((ROOT / ".github/ISSUE_TEMPLATE/bug_report.yml").read_text(encoding="utf-8"))
        fields = {row["id"]: row for row in template["body"] if "id" in row}
        self.assertTrue(any("NVIDIA" in name for name in fields["platform"]["attributes"]["options"]))
        self.assertIn("Source build", fields["installation"]["attributes"]["options"])
        self.assertIn("source", fields["packages"]["attributes"]["description"].lower())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux host arguments")
    def test_container_dry_run(self):
        for platform, flag in {"mlu": "cambricon_dev2", "musa": "MTHREADS_VISIBLE_DEVICES=2",
                               "ppu": "alixpu_ppu2", "npu": "davinci2", "dcu": "renderD130",
                               "nvidia": "device=2"}.items():
            env = dict(os.environ, PLATFORM=platform, CARD="2", ENGINE="docker", DRY_RUN="1",
                       CT2_IMAGE="test:local", WHEELS="/wheels", MODELS="/models",
                       JFK="/audio/jfk.flac", RENDER="/dev/dri/renderD130")
            raw = subprocess.check_output(["bash", str(ROOT / "docker/run.sh"), platform, "smoke"],
                                          env=env, text=True)
            self.assertIn(flag, raw)
            self.assertIn("--pull=never", raw)
            self.assertIn("--network none", raw)
            self.assertNotIn("--privileged", raw)
            self.assertEqual("/wheels" in raw, platform != "nvidia")


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.entries = load("scripts/build/assets.json")
        self.row = dict(next(fetch_assets.select(self.entries, "jfk")))
        self.row["sha256"] = hashlib.sha256(b"sample").hexdigest()

    def test_asset_groups_and_revisions(self):
        for group, count in {"native": 21, "frontend": 5, "jfk": 1, "vad": 1, "all": 27}.items():
            self.assertEqual(len(list(fetch_assets.select(self.entries, group))), count)
        manifest = load("docs/model-sources.json")
        self.assertEqual(tuple(manifest), runner.MODELS)
        for row in manifest.values():
            self.assertRegex(row["revision"], r"^[a-f0-9]{40}$")

    def test_download_verify_no_overwrite(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(fetch_assets, "urlopen", return_value=io.BytesIO(b"sample")) as opened:
                fetch_assets.restore(self.row, root)
                fetch_assets.restore(self.row, root, offline=True)
                fetch_assets.restore(self.row, root)
                self.assertEqual(opened.call_count, 1)
                dest = root / self.row["file"]
                if os.name == "posix":
                    self.assertEqual(dest.stat().st_mode & 0o777, 0o644)
                    dest.chmod(0o600)
                    fetch_assets.restore(self.row, root)
                    self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
                dest.write_bytes(b"existing")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    fetch_assets.restore(self.row, root)
                self.assertEqual(dest.read_bytes(), b"existing")

    def test_wrong_hash_leaves_no_download(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(fetch_assets, "urlopen", return_value=io.BytesIO(b"wrong")), \
                    self.assertRaisesRegex(ValueError, "mismatch"):
                fetch_assets.restore(self.row, root)
            self.assertFalse(any(f.is_file() for f in root.rglob("*")))

    def test_offline_missing_and_paths(self):
        with TemporaryDirectory() as d, patch.object(fetch_assets, "urlopen") as opened:
            with self.assertRaises(FileNotFoundError):
                fetch_assets.restore(self.row, Path(d), offline=True)
            opened.assert_not_called()
        for change in [{"file": "../escape"}, {"file": "/abs"}, {"url": "https://example.org/unpinned"}]:
            with self.assertRaises(ValueError):
                list(fetch_assets.select([{**self.row, **change}], "all"))
        with self.assertRaises(ValueError):
            list(fetch_assets.select([self.row, self.row], "jfk"))

    def test_fingerprints_for_local_models(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "tiny").mkdir()
            (root / "tiny/model.bin").write_bytes(b"model")
            hashes = {"tiny/model.bin": hashlib.sha256(b"model").hexdigest(),
                      "tiny/tokenizer.json": hashlib.sha256(b"tokenizer").hexdigest()}
            with redirect_stdout(io.StringIO()):
                self.assertEqual(models.verify(root, hashes, ["tiny"]), ["MISSING tiny/tokenizer.json"])
                tokenizer = root / "tiny/tokenizer.json"
                tokenizer.write_bytes(b"incorrect")
                self.assertEqual(models.verify(root, hashes, ["tiny"]), ["DIFFERENT tiny/tokenizer.json"])
                tokenizer.write_bytes(b"tokenizer")
                self.assertEqual(models.verify(root, hashes, ["tiny"]), [])


if __name__ == "__main__":
    unittest.main()
