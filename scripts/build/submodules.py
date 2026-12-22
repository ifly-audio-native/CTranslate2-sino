"""Restore the pinned dependencies of a source export without changing existing checkouts."""
import json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2]
for item,req in json.loads(Path(__file__).with_name("submodules.json").read_text()).items():
    path=(root/item).resolve()
    if not path.is_relative_to((root/"third_party").resolve()) or not req["url"].startswith("https://github.com/"):
        raise ValueError(item)
    if not (path/".git").exists():
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(path)
        subprocess.run(["git","clone","--no-checkout",req["url"],str(path)],check=True)
        subprocess.run(["git","checkout","--detach",req["commit"]],cwd=path,check=True)
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=path,text=True).strip()
    if head!=req["commit"] or subprocess.check_output(["git","status","--porcelain"],cwd=path):
        raise RuntimeError("Existing checkout has changes or a different revision: "+item)
    subprocess.run(["git","submodule","update","--init","--recursive"],cwd=path,check=True)
    print(item,head)
