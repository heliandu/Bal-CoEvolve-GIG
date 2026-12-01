"""Optional SSH transport helper for remote GPU execution and result fetching."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zlib

ROOT = "D:/ai_learning/learning_auto_20261107"
TARGET = ROOT + "/bal_coevolve_gig"
PYTHON = "D:/Anaconda3/envs/pytorch11/python.exe"
HERE = Path(__file__).resolve().parent
ARMS = ("full", "wo_tg_pog", "wo_b_cpl", "wo_fp_olc", "wo_inner_gnn")


def run(code, timeout=120):
    prefix = (
        "import sys,os;sys.stdout.reconfigure(encoding='utf-8');"
        "sys.stderr.reconfigure(encoding='utf-8');os.chdir(" + repr(ROOT) + ");\n"
    )
    payload = base64.b64encode(zlib.compress((prefix + code).encode(), 9)).decode()
    ps = (
        "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; "
        "$env:PYTHONDONTWRITEBYTECODE='1'; "
        "[Console]::OutputEncoding=[Text.UTF8Encoding]::new(); "
        f"Set-Location -LiteralPath '{ROOT}'; & '{PYTHON}' -B -c "
        f'"exec(__import__(\'zlib\').decompress(__import__(\'base64\').b64decode(\'{payload}\')))"; '
        "exit $LASTEXITCODE"
    )
    command = [
        "ssh", "-F", "E:/ai_learning/remote_training/ssh_config",
        "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "UpdateHostKeys=no", "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=10",
        "radar-train", "powershell", "-NoProfile", "-NonInteractive",
        "-EncodedCommand", base64.b64encode(ps.encode("utf-16le")).decode(),
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stdout + "\n" + result.stderr)
    return result.stdout


def deploy_package():
    for py_path in sorted(HERE.rglob("*.py")):
        rel = py_path.relative_to(HERE).as_posix()
        raw = py_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        remote_rel = rel.replace("'", "\\'")
        run(
            f"from pathlib import Path\np=Path({TARGET!r})/'{remote_rel}'\n"
            f"p.parent.mkdir(parents=True,exist_ok=True)\n"
            f"t=p.with_suffix('.transfer')\nt.write_bytes(b'')"
        )
        packed = base64.b64encode(zlib.compress(raw, 9)).decode()
        for start in range(0, len(packed), 1400):
            part = packed[start : start + 1400]
            run(
                f"from pathlib import Path\nt=(Path({TARGET!r})/'{remote_rel}').with_suffix('.transfer')\n"
                f"with t.open('ab') as f:f.write({part.encode()!r})"
            )
        out = run(
            f"from pathlib import Path\nimport zlib,base64,hashlib,json,os\n"
            f"f=Path({TARGET!r})/'{remote_rel}'\nt=f.with_suffix('.transfer')\n"
            f"raw=zlib.decompress(base64.b64decode(t.read_bytes()))\n"
            f"assert hashlib.sha256(raw).hexdigest()=={digest!r}\n"
            f"compile(raw,{rel!r},'exec')\n"
            f"tmp=f.with_suffix('.new');tmp.write_bytes(raw);os.replace(tmp,f)\n"
            f"t.unlink()\n"
            f"print(json.dumps(dict(deployed=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())))"
        )
        print(out.strip())


def launch_persistent(mode, arms="full,wo_tg_pog,wo_b_cpl", passes=50):
    digest = hashlib.sha256((HERE / "experiment.py").read_bytes()).hexdigest()
    argv = ["experiment.py", "--mode", mode, "--arms", arms, "--passes", str(passes), "--out-dir", TARGET + "_results"]
    code = (
        f"from pathlib import Path\nimport contextlib, hashlib, json, os, runpy, sys, time\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        f"p = Path({TARGET!r})\n"
        f"assert hashlib.sha256((p / 'experiment.py').read_bytes()).hexdigest() == {digest!r}\n"
        f"out = Path({(TARGET + '_results')!r}); out.mkdir(parents=True, exist_ok=True)\n"
        f"tmp = out / 'Temp'; tmp.mkdir(exist_ok=True)\n"
        f"for k in ['TEMP', 'TMP', 'TMPDIR']: os.environ[k] = str(tmp)\n"
        f"os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'\n"
        f"os.environ['PROJECT_ROOT'] = {ROOT!r}\n"
        f"sys.argv = {argv!r}\n"
        f"receipt = out / 'active_job.json'\n"
        f"receipt.write_text(json.dumps(dict(pid=os.getpid(), mode={mode!r}, arms={arms!r}, passes={passes!r}, started=time.time()), indent=2), encoding='utf-8')\n"
        f"try:\n"
        f"    with (out / ('job_' + {mode!r} + '.log')).open('a', encoding='utf-8', buffering=1) as log:\n"
        f"        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):\n"
        f"            runpy.run_path(str(p / 'experiment.py'), run_name='__main__')\n"
        f"finally:\n"
        f"    receipt.unlink(missing_ok=True)\n"
        f"print('DONE')\n"
    )
    print(run(code, timeout=86400).strip())


def status():
    out_dir = TARGET + "_results"
    code = (
        f"from pathlib import Path\nimport subprocess as sp\n"
        f"p = Path({out_dir!r})\n"
        f"for n in ['STATUS.json', 'active_job.json', 'split_audit.json']:\n"
        f"    f = p / n\n"
        f"    if f.exists(): print(n, f.read_text(encoding='utf-8').strip()[:1200])\n"
        f"for arm in {ARMS!r}:\n"
        f"    for sub in ['preflight.json', 'audit.json']:\n"
        f"        f = p / arm / sub\n"
        f"        if f.exists(): print(f'{{arm}}/{{sub}}', f.read_text(encoding='utf-8').strip()[:400])\n"
        f"print('GPU', sp.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free,memory.total','--format=csv,noheader'], text=True).strip())\n"
    )
    print(run(code, timeout=60).strip())


def fetch():
    out_dir = TARGET + "_results"
    dest_dir = HERE.parent / "results" / "ablation_50ep"
    dest_dir.mkdir(parents=True, exist_ok=True)
    files = ["split_audit.json", "STATUS.json", "ablation_summary.json", "ablation_table.csv", "per_snr.csv"]
    for name in files:
        out = run(
            f"from pathlib import Path\nimport base64\np=Path({out_dir!r})/{name!r}\n"
            f"print(base64.b64encode(p.read_bytes()).decode() if p.exists() else 'MISSING')"
        ).strip()
        if out != "MISSING":
            (dest_dir / name).write_bytes(base64.b64decode(out))
            print("Fetched", name)
    for arm in ARMS:
        for sub in ("preflight.json", "protocol.json", "history.json", "audit.json"):
            out = run(
                f"from pathlib import Path\nimport base64\np=Path({out_dir!r})/{arm!r}/{sub!r}\n"
                f"print(base64.b64encode(p.read_bytes()).decode() if p.exists() else 'MISSING')"
            ).strip()
            if out != "MISSING":
                ad = dest_dir / arm
                ad.mkdir(exist_ok=True)
                (ad / sub).write_bytes(base64.b64decode(out))
                print("Fetched", f"{arm}/{sub}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["deploy", "preflight", "train", "status", "fetch"])
    parser.add_argument("--arms", default="full,wo_tg_pog,wo_b_cpl")
    parser.add_argument("--passes", type=int, default=50)
    args = parser.parse_args()
    if args.action == "deploy":
        deploy_package()
    elif args.action == "preflight":
        launch_persistent("preflight", arms=args.arms, passes=args.passes)
    elif args.action == "train":
        launch_persistent("train", arms=args.arms, passes=args.passes)
    elif args.action == "status":
        status()
    elif args.action == "fetch":
        fetch()


if __name__ == "__main__":
    main()
