"""Check relative links and functional test inputs without accelerator dependencies."""
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from project_version import read_version
from run_platform_tests import DEVICES, JFK_SHA256, MODELS

PUBLIC = [
    "README.md", "README_EN.md", "CHANGELOG.md",
    "docs/models.md", "docs/testing.md", "docs/README.md",
    "docs/guide.md", "docs/guide_zh.md", "docs/flash-attention.md",
    "docs/installation.md", "docs/benchmark.md", "docs/build.md",
    "docs/supported-platforms.md", "docs/release.md", "docker/README.md",
    "scripts/benchmark/README.md", "faster-whisper/README.md",
    "SECURITY.md", "CONTRIBUTING.md", "docs/release-checklist.md",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_wer(files):
    """Compare each translated table with the full-split scores, using the displayed A800 baseline."""
    platforms = ("NPU", "MLU", "MUSA", "PPU", "DCU")
    report = files["docs/benchmark.md"]
    for split in ("TEST_CLEAN", "TEST_OTHER"):
        heading = split.replace("_", "-").capitalize()
        section = report.partition(f"### {heading} · WER (%)\n\n")[2]
        lines = section.partition("\n\n")[0].splitlines()
        require(len(lines) == len(MODELS) + 2, f"Missing {split} benchmark table")
        columns = lines[0].strip("| ").split(" | ")
        tables = []
        for name in ("README.md", "README_EN.md"):
            section = files[name].partition(f"**{split}**\n\n")[2]
            rows = section.partition("\n\n")[0].splitlines()[2:]
            require(len(rows) == len(MODELS), f"{name}: missing {split} WER rows")
            tables.append(rows)
        require(tables[0] == tables[1], f"{split}: inconsistent WER data across languages")
        for model, row, line in zip(MODELS, tables[0], lines[2:]):
            cells = row.strip("| ").split(" | ")
            scores = dict(zip(columns, line.strip("| ").split(" | "), strict=True))
            label = f"{split} {model}"
            require(len(cells) == len(platforms) + 2 and scores["Model"] == model
                    and cells[0].strip("`") == model.removesuffix("-ct2"), f"{label}: wrong WER row")
            require(re.fullmatch(r"\d+\.\d{3}%", cells[1]), f"{label}: invalid A800 WER")
            baseline = Decimal(cells[1][:-1])
            require(baseline > 0, f"{label}: expected a positive A800 WER")
            for platform, cell in zip(platforms, cells[2:]):
                score = Decimal(scores[platform])
                delta = ((score - baseline) * 100 / baseline).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                change = f"{delta:+.2f}%" if delta else "0.00%"
                expected = f"{score:.3f}%<br>({change})"
                require(cell == expected, f"{label} {platform}: expected {expected}, found {cell}")


def main():
    files = {name: (ROOT / name).read_text(encoding="utf8") for name in PUBLIC}
    links = 0
    for name, text in files.items():
        require(text.count("```") % 2 == 0 and text.count("~~~") % 2 == 0, f"{name}: unbalanced fences")
        for ref in re.findall(r"\[[^\]\n]+\]\(([^)\s]+)\)", text):
            if ref.startswith(("https://", "http://", "mailto:")):
                continue
            rel, _, anchor = ref.partition("#")
            target = ((ROOT / name).parent / rel).resolve() if rel else ROOT / name
            require(target.is_relative_to(ROOT) and target.exists(), f"{name}: missing {ref}")
            if anchor:
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf8"), re.M)
                ids = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                require(anchor in ids, f"{name}: missing anchor {ref}")
            links += 1
    project = read_version()
    tag = f"v{project}"
    require(f"## {tag}" in files["CHANGELOG.md"].splitlines(), f"Missing changelog entry for {tag}")
    for name in ("README.md", "README_EN.md", "docs/release.md"):
        require(f"https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/{tag}" in files[name],
                f"{name}: missing release link for {tag}")
    for name in ("README.md", "README_EN.md"):
        text = files[name]
        require(f" {project}](VERSION)" in text, f"{name}: missing project version")
        require(all(f"`{key}`" in text for key in DEVICES), f"{name}: missing platform")
        require(all(f"`{model}`" in text for model in MODELS), f"{name}: missing model")
        require(not re.search(r"\bthroughput\b|吞吐量|峰值显存", text, re.I),
                f"{name}: keep throughput and memory figures in the dedicated document")
    check_wer(files)
    fixtures = json.loads((ROOT / "scripts/build/assets.json").read_text(encoding="utf8"))
    jfk = next(f for f in fixtures if f["file"] == "faster-whisper/tests/data/jfk.flac")
    require(jfk["sha256"] == JFK_SHA256, "Unexpected JFK fixture")
    inputs = json.loads((ROOT / "docs/input-hashes.json").read_text(encoding="utf8"))
    require(set(inputs) == set(DEVICES) - {"nvidia"}, "Unexpected benchmark platforms")
    for platform, entries in inputs.items():
        require(entries["audio/jfk.flac"] == JFK_SHA256, platform + ": wrong audio hash")
        for model in MODELS:
            for asset in ("model.bin", "tokenizer.json"):
                require(re.fullmatch("[a-f0-9]{64}", entries[f"{model}/{asset}"]),
                        f"{platform}: invalid {model} hash")
    ids = (ROOT / "scripts/benchmark/clean-1000.txt").read_text().splitlines()
    require(len(ids) == len(set(ids)) == 1000 and ids == sorted(ids), "Invalid batch order")
    print(f"{len(files)} documents, {links} relative links, {len(DEVICES)} platforms, "
          f"{len(MODELS)} models and {len(ids)} batch IDs verified")


if __name__ == "__main__":
    main()
