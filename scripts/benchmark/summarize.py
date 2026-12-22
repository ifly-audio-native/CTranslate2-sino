"""Verify all required rows and summarize a reference run. No accelerator needed."""
import argparse
import json
import math
import os
import statistics
from pathlib import Path

MODELS = ("tiny", "tiny.en", "base.en", "small", "small.en", "distil-large-v3.5-ct2", "large-v3")
SPLITS = {"TEST_CLEAN": (2620, 52576), "TEST_OTHER": (2939, 52343)}


def require(test, message):
    if not test:
        raise ValueError(message)


def get_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def wer(rows, n, words):
    require(len(rows) == n and all("error" not in r for r in rows), "missing or failed utterance")
    total = sum(r["N"] for r in rows)
    require(total == words, "reference word count differs")
    errors = sum(r["S"] + r["D"] + r["I"] for r in rows)
    return 100 * errors / total


def report(folder, name, data):
    result = {}
    for split, (n, words) in SPLITS.items():
        rows = [json.loads(x) for x in (folder / f"wer-{name}-{split}.jsonl").read_text().splitlines()]
        ids = set(get_json(data / split / "meta.origin.json")["samples"])
        require(len(ids) == n and {r["id"] for r in rows} == ids, "different utterance IDs")
        result[split + "_wer_pct"] = wer(rows, n, words)
    trials = get_json(folder / f"long-{name}.json")["runs"]
    require(len(trials) == 10 and all(t["seconds"] > 0 and math.isclose(t["duration"], 247.320) for t in trials), "invalid long audio")
    mean = statistics.fmean(t["seconds"] for t in trials)
    result.update(mean_s=mean, audio_seconds_per_second=247.32 / mean)
    if name in ("tiny", "small", "large-v3"):
        ids = Path(__file__).with_name("clean-1000.txt").read_text().splitlines()
        require(len(set(ids)) == len(ids) == 1000, "bad subset")
        for cap in (1, 32):
            prefix = f"batch-{name}-{cap}-off"
            trials = get_json(folder / (prefix + ".json"))["trials"]
            require([t["round"] for t in trials] == [1, 2, 3], "expected three individual trials")
            scores = []
            for trial in trials:
                rows = get_json(folder / f"{prefix}-{trial['round']}-rows.json")
                require(list(rows) == ids, "subset order differs")
                require([x[0] for x in trial["actual"]] == [min(cap, 1000 - j) for j in range(0, 1000, cap)], "wrong first-window batches")
                require(0 < trial["seconds"] <= trial["wall"], "bad timing")
                scores.append(wer(list(rows.values()), 1000, 20749))
                require(math.isclose(scores[-1], trial["wer"]), "WER mismatch")
            result[f"B{cap}"] = dict(
                transcription=statistics.median(7556.4850625 / r["seconds"] for r in trials),
                end_to_end=statistics.median(7556.4850625 / r["wall"] for r in trials),
                wer_pct=statistics.median(scores),
            )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--folder", type=Path, default=Path("transcripts"))
    cli.add_argument("--data", type=Path, default=Path(os.environ.get("CT2_DATA_DIR", "/data")))
    args = cli.parse_args()
    models = [args.model] if args.model else MODELS
    print(json.dumps({m: report(args.folder, m, args.data) for m in models}, indent=2, allow_nan=False))

