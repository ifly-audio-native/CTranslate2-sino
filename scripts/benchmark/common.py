import sys, io, ctypes, json, lmdb, re, time, traceback, os
from pathlib import Path
from time import perf_counter as now
from rapidfuzz.distance import Levenshtein
from collections import Counter
import ctranslate2 as ct
import faster_whisper as fw
from faster_whisper import WhisperModel

if not __debug__:
    raise RuntimeError("Benchmark validation requires assertions. Remove -O.")
platform = os.environ.get("CT2_BENCH_PLATFORM", "ppu").lower()
device, library, barrier = {
    "ppu": ("cuda", "libcudart.so.12", "cudaDeviceSynchronize"),
    "musa": ("cuda", "libmusart.so.4", "musaDeviceSynchronize"),
    "mlu": ("mlu", "libcnrt.so", "cnrtSyncDevice"),
    "npu": ("ascend", "libascendcl.so", "aclrtSynchronizeDevice"),
    "dcu": ("cuda", "libamdhip64.so", "hipDeviceSynchronize"),
}[platform]
assert ct.__version__ == ("4.8.3" if platform == "dcu" else "4.9.3")
assert fw.__version__ == "1.2.1"
assert os.environ.get("CT2_ASCEND_FUSED_ATTENTION", "off") in ("", "off")
assert all(v in ("0", "") for k, v in os.environ.items() if k.startswith("CT2_MLU_COMPARE_CNNL_"))
rt = ctypes.CDLL(library)
if platform == "npu":
    assert ct.get_device_count("ascend") == 1
    assert rt.aclrtSetDevice(0) == 0
elif platform == "mlu":
    assert ct.get_mlu_device_count() == 1
else:
    assert ct.get_cuda_device_count() == 1
barrier_call = getattr(rt, barrier)
barrier_call.argtypes = []
barrier_call.restype = ctypes.c_int


def sync():
    code = barrier_call()
    if code:
        raise RuntimeError(f"{barrier} failed with status {code}")


def decode_flac(blob):
    if platform == "mlu":
        import soundfile as sf
        audio, rate = sf.read(io.BytesIO(blob), dtype="float32")
        assert rate == 16000 and audio.ndim == 1
        return audio
    from faster_whisper.audio import decode_audio
    return decode_audio(io.BytesIO(blob), sampling_rate=16000)


def load(name, fa=False):
    assert name in ("tiny", "tiny.en", "base.en", "small", "small.en", "distil-large-v3.5-ct2", "large-v3")
    assert not fa
    models_dir = os.environ.get("CT2_MODELS_DIR", "/models")
    m = WhisperModel(
        os.path.join(models_dir, name),
        device=device,
        device_index=0,
        compute_type="float16",
        cpu_threads=1,
        num_workers=1,
        flash_attention=fa,
        local_files_only=True,
    )
    assert (m.model.device, m.model.compute_type) == (device, "float16")
    libs = set(
        l.split()[-1]
        for l in Path("/proc/self/maps").read_text().splitlines()
        if "libctranslate2.so" in l
    )
    assert libs == {str(Path(ct.__file__).parent / "libctranslate2.so.4")}, libs
    print("MODEL", name, fa, m.model.device, m.model.compute_type, libs, flush=True)
    sync()
    return m


def database(p):
    return lmdb.open(
        str(p / "data_0.lmdb"), readonly=True, lock=False, subdir=False, readahead=False
    )


def words(s):
    return re.sub("[^A-Z0-9']", " ", s.upper().replace("’", "'")).split()


def score(ref, hyp):
    a, b = words(ref), words(hyp)
    c = Counter(op.tag for op in Levenshtein.editops(a, b))
    return dict(
        S=c["replace"], D=c["delete"], I=c["insert"], N=len(a), errors=sum(c.values())
    )


def flags(seg, dur):
    ts = []
    rep = []
    last = 0
    for i, r in enumerate(seg):
        if not last - 1e-6 <= r["start"] <= r["end"] <= dur + 1e-6:
            ts.append(i)
        if i and r["text"].strip() == seg[i - 1]["text"].strip():
            rep.append(i)
        last = r["end"]
    text = " ".join(r["text"].strip() for r in seg).strip()
    w = words(text)
    loop = any(
        w[i : i + k] * 4 == w[i : i + 4 * k]
        for k in range(1, 5)
        for i in range(len(w) - 4 * k + 1)
    )
    return dict(
        text=text,
        empty=not text,
        empty_segments=[i for i, r in enumerate(seg) if not r["text"].strip()],
        ts=ts,
        repeat=rep,
        loop=loop,
    )


def trans(m, x, beam):
    t = now()
    it, info = m.transcribe(
        x,
        language="en",
        task="transcribe",
        beam_size=beam,
        best_of=1,
        temperature=0.0,
        vad_filter=False,
        condition_on_previous_text=False,
        without_timestamps=False,
        word_timestamps=False,
    )
    rows = list(it)
    sync()
    elapsed = now() - t
    eot = m.hf_tokenizer.token_to_id("<|endoftext|>")
    assert eot is not None and eot not in info.transcription_options.suppress_tokens
    seg = [dict(text=s.text, start=s.start, end=s.end) for s in rows]
    return dict(
        seconds=elapsed,
        duration=info.duration,
        eot=eot,
        segments=seg,
        **flags(seg, info.duration)
    )


def save(path, d):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, default=float))
    tmp.replace(path)
