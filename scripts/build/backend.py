"""Build a local, relocatable Linux wheel from an installed 4.9.3 tree."""
import argparse,os,platform,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "scripts"))
from project_version import build_version

parser=argparse.ArgumentParser()
parser.add_argument('target',choices=['mlu','musa','ascend'])
parser.add_argument('prefix',type=Path)
parser.add_argument('--prepare-only',action='store_true',help='Validate staging logic without compiling or installing')
args=parser.parse_args()
try:
    project = build_version()
except (OSError, ValueError) as exc:
    parser.error(str(exc))
prefix=args.prefix.resolve()
machine='aarch64' if args.target=='ascend' else 'x86_64'
if not args.prepare_only and (sys.platform!='linux' or platform.machine()!=machine or sys.version_info[:2]!=(3,10)):
    parser.error('Use Linux '+machine+' with CPython 3.10')
with tempfile.TemporaryDirectory(prefix='ct2-wheel-') as work:
    stage=Path(work)/'python'
    shutil.copytree(root/'python',stage,ignore=shutil.ignore_patterns('build','dist','*.so*','*.egg-info','__pycache__'))
    shutil.copyfile(root/'LICENSE',stage/'LICENSE')
    setup=stage/'setup.py'
    src=setup.read_text()
    i=src.index('elif sys.platform == "linux":')
    j=src.index('ctranslate2_module',i)
    src=src[:i]+'''elif sys.platform == "linux":
    cflags += ["-fPIC", "-g0"]
    ldflags += ["-Wl,--strip-debug", "-Wl,-rpath,$ORIGIN"]
    package_data["ctranslate2"] = ["libctranslate2.so.4"]

'''+src[j:]
    compile(src,str(setup),'exec')
    setup.write_text(src)
    if args.prepare_only:
        print(f'Staging check passed for {args.target}.{project}. No compilation performed.')
        sys.exit(0)
    lib=next((prefix/k/'libctranslate2.so.4.9.3' for k in ['lib','lib64'] if (prefix/k/'libctranslate2.so.4.9.3').is_file()),None)
    if not lib or not (prefix/'include/ctranslate2').is_dir():parser.error('Missing the installed library or headers')
    shutil.copyfile(lib,stage/'ctranslate2/libctranslate2.so.4')
    env=dict(os.environ,CTRANSLATE2_ROOT=str(prefix),CT2_LOCAL_VERSION=args.target+'.'+project)
    subprocess.run([sys.executable,'setup.py','bdist_wheel'],check=True,cwd=stage,env=env)
    wheel,=(stage/'dist').glob('*.whl')
    subprocess.run([sys.executable, str(root/'scripts/build/finalize_wheel.py'), str(wheel)], check=True)
    with zipfile.ZipFile(wheel) as z:
        if z.testzip() or 'ctranslate2/libctranslate2.so.4' not in z.namelist():raise ValueError('Incomplete wheel')
        ext,=[n for n in z.namelist() if n.startswith('ctranslate2/_ext.') and n.endswith('.so')]
        for member in [ext,'ctranslate2/libctranslate2.so.4']:
            path=Path(work)/Path(member).name
            path.write_bytes(z.read(member))
            elf=subprocess.check_output(['readelf','-d',path],text=True)
            paths=[line.split('[')[1].split(']')[0] for line in elf.splitlines() if '(RPATH)' in line or '(RUNPATH)' in line]
            if (member==ext and paths!=['$ORIGIN']) or any(p not in ('$ORIGIN','') for p in paths):raise ValueError(paths)
    (root/'dist').mkdir(exist_ok=True)
    with (root/'dist'/wheel.name).open('xb') as output:
        output.write(wheel.read_bytes())
    print(root/'dist'/wheel.name)
