from common import *
import numpy as np
from types import SimpleNamespace
from faster_whisper import BatchedInferencePipeline
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.transcribe import get_suppressed_tokens

_, name, b, fa = sys.argv[1:5]
trace = len(sys.argv) > 5
batch = int(b)
assert sys.argv[1] == "batch" and fa == "off" and batch in (1, 32)
assert name in ("tiny", "small", "large-v3")
data_dir = Path(os.environ.get("CT2_DATA_DIR", "/data"))
p = data_dir / "TEST_CLEAN"
meta = json.loads((p / "meta.json").read_text())
samples = meta["samples"]
keys = list(samples)
assert keys == (Path(__file__).resolve().parent / "clean-1000.txt").read_text().splitlines()
assert keys == sorted(keys) and len(keys) == 1000 and meta["seed"] == 42
assert sum(s["num_samples"] for s in samples.values()) == 120903761
duration = 120903761 / 16000
assert all(s["shard_id"] == 0 and s["sample_rate"] == 16000 for s in samples.values())
t = now()
m = load(name, fa == "on")
loadtime = now() - t


class GroupedPipeline(BatchedInferencePipeline):
    def forward(self, features, tokenizer, metadata, options):
        self.groups = super().forward(features, tokenizer, metadata, options)
        return self.groups


pipe = GroupedPipeline(m)
tok = Tokenizer(
    m.hf_tokenizer, m.model.is_multilingual, task="transcribe", language="en"
)
supp = get_suppressed_tokens(tok, [-1])
assert tok.eot not in supp
opts = SimpleNamespace(
    language="en",
    task="transcribe",
    initial_prompt=None,
    without_timestamps=False,
    hotwords=None,
    max_new_tokens=None,
    multilingual=False,
    beam_size=1,
    best_of=1,
    patience=1,
    length_penalty=1,
    suppress_blank=True,
    suppress_tokens=supp,
    temperatures=[0.0],
    repetition_penalty=1,
    no_repeat_ngram_size=0,
    word_timestamps=False,
    vad_filter=False,
    condition_on_previous_text=False,
)
native = m.model


class Observe:
    def __getattr__(self, k):
        return getattr(native, k)

    def encode(self, x, *a, **kw):
        enc.append(int(x.shape[0]))
        return native.encode(x, *a, **kw)

    def generate(self, x, prompts, *a, **kw):
        gen.append(len(prompts))
        return native.generate(x, prompts, *a, **kw)


m.model = Observe()


def run(group):
    global enc, gen
    audio = {}
    for k in group:
        x = decode_flac(tx.get(k.encode()))
        assert len(x) == samples[k]["num_samples"] and len(x) > 0, k
        audio[k] = x
    t = now()
    rows = {k: [] for k in group}
    enc = []
    gen = []
    for offset in range(0, max(map(len, audio.values())), 480000):
        active = [k for k in group if len(audio[k]) > offset]
        chunks = [audio[k][offset : offset + 480000] for k in active]
        if platform in ("mlu", "dcu"):
            boundaries = np.r_[0, np.cumsum([len(x) for x in chunks])]
            times = np.nextafter(boundaries / 16000, np.inf)
            assert [int(v * 16000) for v in times] == list(boundaries)
            clips = [dict(start=float(a), end=float(b)) for a, b in zip(times, times[1:])]
            segments, _ = pipe.transcribe(
                np.concatenate(chunks), batch_size=len(active), clip_timestamps=clips,
                task="transcribe", language="en", vad_filter=False, best_of=1,
                without_timestamps=False, word_timestamps=False, beam_size=1,
                condition_on_previous_text=False, temperature=0.0,
            )
            list(segments)
            out = []
            for i, group_items in enumerate(pipe.groups):
                shift = (offset - boundaries[i]) / 16000
                out.append([dict(text=v["text"], start=float(v["start"] + shift),
                                 end=float(v["end"] + shift)) for v in group_items])
        else:
            features = np.stack(
                [pad_or_trim(m.feature_extractor(x)[..., :-1]) for x in chunks]
            )
            metadata = [
                dict(offset=offset / 16000, duration=len(x) / 16000) for x in chunks
            ]
            out = pipe.forward(features, tok, metadata, opts)
        for k, items in zip(active, out, strict=True):
            rows[k].extend(items)
    texts = {k: " ".join(r["text"].strip() for r in v).strip() for k, v in rows.items()}
    sync()
    sec = now() - t
    assert enc == gen and enc[0] == len(group), (enc, gen)
    assert enc == [sum(len(v) > j for v in audio.values()) for j in range(0, max(map(len, audio.values())), 480000)]
    return sec, enc, texts, rows


db = database(p)
key = "-".join(sys.argv[1:5])
with db.begin() as tx:
    if trace:
        print("TRACE", key, run(keys[:batch])[1])
        sys.exit()
    warm = []
    for k in keys[:3]:
        t = now()
        run([k])
        warm.append(now() - t)
    result = dict(load=loadtime, warm=warm, eot=tok.eot, trials=[])
    path = "transcripts/" + key + ".json"
    save(path, result)
    for i in range(3):
        el = 0
        actual = []
        rows = {}
        texts = {}
        start = now()
        for j in range(0, 1000, batch):
            sec, sizes, txt, seg = run(keys[j : j + batch])
            el += sec
            actual.append(sizes)
            rows.update(seg)
            texts.update(txt)
        wall = now() - start
        assert list(texts) == keys
        assert [x[0] for x in actual] == [
            len(keys[j : j + batch]) for j in range(0, 1000, batch)
        ]
        detail = {}
        c = Counter()
        for k in keys:
            f = flags(rows[k], samples[k]["num_samples"] / 16000)
            assert f["text"] == texts[k]
            sc = score(samples[k]["text"], texts[k])
            c.update(sc)
            c.update(
                {
                    a: int(bool(f[a]))
                    for a in ["empty", "ts", "loop", "repeat", "empty_segments"]
                }
            )
            detail[k] = dict(**f, **sc, segments=rows[k])
        trial = dict(
            round=i + 1,
            wall=wall,
            seconds=el,
            throughput=duration / el,
            e2e=duration / wall,
            wer=c["errors"] * 100 / c["N"],
            **c
        )
        print(key, trial, flush=True)
        save("transcripts/" + key + "-" + str(i + 1) + "-rows.json", detail)
        result["trials"].append(dict(**trial, actual=actual))
        save(path, result)
