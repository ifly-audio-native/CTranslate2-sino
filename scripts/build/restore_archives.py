"""Restore pinned top-level submodule archives to an empty Linux source export."""
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def restore(root, dest, pin, cache):
    directory = root / dest
    if directory.parent != root / "third_party" or directory.is_symlink():
        raise ValueError(dest)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"{dest} is populated. Use a fresh export.")
    filename = pin["commit"] + ".tar.gz"
    with tempfile.TemporaryDirectory(dir=root / "third_party") as work:
        if cache:
            archive = cache / filename
        else:
            archive = Path(work) / filename
            with urllib.request.urlopen(pin["source"], timeout=120) as stream, archive.open("wb") as out:
                shutil.copyfileobj(stream, out)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError(f"Unexpected checksum for {filename}. Check the upstream revision first.")
        with tarfile.open(archive) as tar:
            # The platform builds use headers and sources. GitHub also includes
            # documentation symlinks that do not work on every host.
            top = pin["archive_root"]
            for item in tar:
                if not item.isfile():
                    continue
                names = item.name.split("/")
                if names[0] != top or ".." in names or "\\" in item.name or ":" in item.name:
                    raise ValueError(item.name)
                target = Path(work).joinpath("tree", *names[1:])
                target.parent.mkdir(exist_ok=True, parents=True)
                with tar.extractfile(item) as stream, target.open("xb") as out:
                    shutil.copyfileobj(stream, out)
                target.chmod(0o755 if item.mode & 0o111 else 0o644)
        tree = Path(work) / "tree"
        if not (tree / "CMakeLists.txt").is_file():
            raise ValueError(f"Invalid upstream root for {dest}")
        if directory.exists():
            directory.rmdir()  # Only an already verified empty placeholder
        tree.rename(directory)
    print(dest, pin["commit"], "OK", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, help="Read COMMIT.tar.gz files without network access")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[2]
    specs = Path(__file__).parent
    pins = json.loads((specs / "submodules.json").read_text())
    archives = json.loads((specs / "archives.json").read_text())
    if (root / ".git").exists():
        cli.error("Run in an unpacked source archive. For Git checkouts use git submodule update.")
    for dest, req in pins.items():
        p = archives[dest]
        if p["commit"] != req["commit"] or not p["source"].startswith("https://codeload.github.com/"):
            raise ValueError(dest)
        restore(root, dest, p, args.cache)


if __name__ == "__main__":
    main()

