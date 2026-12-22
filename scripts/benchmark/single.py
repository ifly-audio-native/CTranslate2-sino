from common import *

kind, name, *rest = sys.argv[1:]
key = "-".join(sys.argv[1:])
assert (kind == "wer" and rest in [["TEST_CLEAN"], ["TEST_OTHER"]]) or (kind == "long" and not rest)
m = load(name)
if kind == "long":
    inputs_dir = os.environ.get("CT2_INPUT_DIR", "/inputs")
    jfk = trans(m, os.path.join(inputs_dir, "jfk.flac"), 1)
    print("JFK", jfk["text"])
    audio = os.path.join(inputs_dir, "scottish.wav")
    warm = trans(m, audio, 1)
    runs = []
    for i in range(10):
        r = trans(m, audio, 1)
        assert abs(r["duration"] - 247.32) < 1e-6
        runs.append(r)
        print(key, i + 1, r["seconds"], flush=True)
    save("transcripts/" + key + ".json", dict(jfk=jfk, warm=warm, runs=runs))
else:
    p = Path(os.environ.get("CT2_DATA_DIR", "/data")) / rest[0]
    meta = json.loads((p / "meta.origin.json").read_text())
    s = meta["samples"]
    keys = sorted(s)
    assert len(keys) == meta["total_samples"]
    db = database(p)
    with db.begin() as tx, open("transcripts/" + key + ".jsonl", "w") as f:

        def one(k):
            st = now()
            raw = tx.get(k.encode())
            read = now() - st
            assert raw and s[k]["sample_rate"] == 16000
            r = trans(m, decode_flac(raw) if platform == "mlu" else io.BytesIO(raw), 5)
            assert abs(r["duration"] - s[k]["num_samples"] / 16000) < 0.0001
            return dict(
                id=k, read=read, ref=s[k]["text"], **r, **score(s[k]["text"], r["text"])
            )

        save("transcripts/" + key + "-warm.json", [one(k) for k in keys[:3]])
        fail = 0
        for i, k in enumerate(keys, 1):
            try:
                r = one(k)
            except Exception:
                fail += 1
                r = dict(id=k, error=traceback.format_exc())
                print(r)
            print(json.dumps(r, ensure_ascii=False), file=f)
            if i % 100 == 0 or i == len(keys) or i == 1:
                f.flush()
                print(key, i, fail, time.time(), flush=True)
            if fail >= 5 and fail == i:
                raise RuntimeError("systemic errors")
        if fail:
            sys.exit(3)
