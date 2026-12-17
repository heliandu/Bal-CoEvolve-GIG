"""Single-A100 3-Way Parallel Supervisor for Unified Pure 4-Term Staircase Calibration.

Runs `clean_1pct`, `clean_5pct`, and `clean_10pct` concurrently as 3 isolated subprocesses
on a single high-VRAM GPU (e.g., Colab A100-SXM4-40GB / 80GB; combined peak VRAM ~6.6 GB),
multiplexing live logs (`[1pct]`, `[5pct]`, `[10pct]`), resuming seamlessly from any existing
epoch checkpoints, and optionally running `staircase_eval_test.py` once all 3 replay audits PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_pipe(tag: str, pipe) -> None:
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            print(f"[{tag}] {line.rstrip()}", flush=True)
    finally:
        pipe.close()


def stage_test_files(drive_root: Path, workspace: Path) -> None:
    cs_path = drive_root / "checksums_sha256.json"
    if not cs_path.exists():
        return
    checksums = json.loads(cs_path.read_text(encoding="utf-8"))
    for rel, meta in checksums.items():
        if "_test." not in rel:
            continue
        src = drive_root / rel
        dst = workspace / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and dst.stat().st_size == meta["size"] and sha256_file(dst) == meta["sha256"]):
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            assert sha256_file(dst) == meta["sha256"], f"Test SHA256 mismatch: {rel}"
        print(f"[eval-stage] Staged & verified {rel}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", type=str, default="1pct,5pct,10pct")
    ap.add_argument("--passes", type=int, default=38)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--allow-rebind-resume", action="store_true")
    ap.add_argument("--project-root", type=str, default="/content/workspace")
    ap.add_argument("--work-dir", type=str, default="/content/work_results/clean_staircase_38ep")
    ap.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/Radar17_Unified_NoAdapt")
    ap.add_argument("--drive-sync-dir", type=str, default="/content/drive/MyDrive/Radar17_Unified_NoAdapt/results_clean_staircase_38ep")
    ap.add_argument("--stagger-sec", type=float, default=6.0)
    ap.add_argument("--run-test-eval", action="store_true", default=True)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    work_dir = Path(args.work_dir).resolve()
    drive_root = Path(args.drive_root).resolve()
    drive_sync = Path(args.drive_sync_dir).resolve()
    workspace = Path(args.project_root).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_sync.mkdir(parents=True, exist_ok=True)

    # Clean up any leftover .tmp files from interrupted previous runs
    for folder in (work_dir, drive_sync):
        if folder.exists():
            for p in folder.rglob("*.tmp*"):
                if p.is_file():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    ratios = [r.strip() for r in args.ratios.split(",") if r.strip()]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PROJECT_ROOT"] = str(workspace)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    procs: dict[str, subprocess.Popen] = {}
    threads: list[threading.Thread] = []

    print(f"=== Launching {len(ratios)} parallel ratios on single GPU: {ratios} ===", flush=True)
    for idx, r in enumerate(ratios):
        if idx > 0 and args.stagger_sec > 0:
            time.sleep(args.stagger_sec)
        cmd = [
            sys.executable,
            "-u",
            str(repo_root / "hmi_decoupled" / "staircase_experiment.py"),
            "--ratio",
            r,
            "--mode",
            "train",
            "--passes",
            str(args.passes),
            "--batch-size",
            str(args.batch_size),
            "--project-root",
            str(workspace),
            "--work-dir",
            str(work_dir),
            "--drive-sync-dir",
            str(drive_sync),
        ]
        if args.steps_per_epoch is not None:
            cmd.extend(["--steps-per-epoch", str(args.steps_per_epoch)])
        if args.allow_rebind_resume:
            cmd.append("--allow-rebind-resume")
        p = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        procs[r] = p
        t = threading.Thread(target=stream_pipe, args=(r, p.stdout), daemon=True)
        t.start()
        threads.append(t)
        print(f"[spawned] {r} -> PID {p.pid}", flush=True)

    last_smi = time.monotonic()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(10)
        if time.monotonic() - last_smi >= 120.0:
            last_smi = time.monotonic()
            try:
                smi = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                    text=True,
                ).strip()
                alive = [r for r, p in procs.items() if p.poll() is None]
                print(f"[gpu-monitor] {smi} | active={alive}", flush=True)
            except Exception:
                pass

    for t in threads:
        t.join(timeout=5.0)

    codes = {r: p.returncode for r, p in procs.items()}
    print(f"=== All parallel training processes exited: {codes} ===", flush=True)
    if any(c != 0 for c in codes.values()):
        raise SystemExit(f"One or more ratios failed: {codes}")

    for r in ratios:
        aud_p = work_dir / f"clean_{r}" / "audit.json"
        assert aud_p.exists(), f"Missing audit.json for {r}"
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        assert aud.get("status") == "PASS" and aud.get("extra_infer_params") == 0 and aud.get("max_prob_diff") == 0.0
        print(f"[audit-PASS] clean_{r}: Val={aud['val_accuracy']*100:.2f}%, High={aud['high_accuracy']*100:.2f}%, Low={aud['low_accuracy']*100:.2f}%, ECE={aud['ece']:.4f}", flush=True)

    if args.run_test_eval:
        print("=== Staging unseen test set and running staircase_eval_test.py ===", flush=True)
        stage_test_files(drive_root, workspace)
        ev_cmd = [
            sys.executable,
            "-u",
            str(repo_root / "hmi_decoupled" / "staircase_eval_test.py"),
            "--project-root",
            str(workspace),
            "--work-dir",
            str(work_dir),
            "--drive-sync-dir",
            str(drive_sync),
            "--expect-epoch",
            str(args.passes),
        ]
        subprocess.run(ev_cmd, cwd=str(repo_root), env=env, check=True)
        print("=== SINGLE_A100_PARALLEL_ALL_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
