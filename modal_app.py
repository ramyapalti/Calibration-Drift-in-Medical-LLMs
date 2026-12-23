"""Run medcal training/evaluation as Modal jobs on a cloud L4 GPU.

Setup and all commands: docs/MODAL.md. Quick reference (from the repo root):

    modal run --detach modal_app.py --task train --args "<medcal.train args> --resume --out-dir /runs/<name>"
    modal run modal_app.py --task evaluate --args "<medcal.evaluate args> --output-dir /runs/<name>"

Outputs are saved on the persistent Modal Volume "medcal-runs" (mounted at /runs); paths
outside /runs are rejected because they would be lost when the job ends.
"""
from __future__ import annotations

import io
import shlex
import subprocess
import sys
import threading

import modal

GPU = "L4"
MAX_HOURS = 8  # per-job cap to protect the free credit; a run that hits it resumes when re-run
RUNS_DIR = "/runs"
COMMIT_EVERY_SEC = 60

app = modal.App("medcal")
runs = modal.Volume.from_name("medcal-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("medcal-hf-cache", create_if_missing=True)  # model/dataset downloads

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .env({"HF_HOME": "/hf-cache", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("medcal", remote_path="/root/medcal", ignore=["__pycache__"])
)

_job = app.function(
    image=image,
    gpu=GPU,
    volumes={RUNS_DIR: runs, "/hf-cache": hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=MAX_HOURS * 60 * 60,
    # No automatic retries: a failure stops once; re-run the same command (with --resume) to continue.
)


def _check_paths(argv, flag):
    if flag not in argv:
        raise SystemExit(f"Pass {flag} {RUNS_DIR}/<name>; outputs outside {RUNS_DIR} are lost when the job ends.")
    path = argv[argv.index(flag) + 1]
    if not path.startswith(RUNS_DIR + "/"):
        raise SystemExit(f"{flag} must be under {RUNS_DIR}/ (got {path!r}); other paths are not saved.")


def _run(module, args):
    argv = shlex.split(args)
    # Persist checkpoints/logs to the Volume while the job runs, not only at exit,
    # so a crash or preemption loses at most COMMIT_EVERY_SEC of saved files.
    stop = threading.Event()

    def committer():
        while not stop.wait(COMMIT_EVERY_SEC):
            try:
                runs.commit()
            except Exception as exc:  # keep training even if one commit fails
                print("Volume commit failed:", exc, flush=True)

    thread = threading.Thread(target=committer, daemon=True)
    thread.start()
    try:
        subprocess.run([sys.executable, "-m", module, *argv], cwd="/root", check=True)
    finally:
        stop.set()
        thread.join()
        runs.commit()
        hf_cache.commit()


@_job
def train(args: str):
    _run("medcal.train", args)


@_job
def evaluate(args: str):
    _run("medcal.evaluate", args)


LOCAL_OUTPUTS = "outputs"  # git-ignored; downloads mirror the Volume layout under here


def _volume_rel(path):
    """'/runs/ce_full_s42' or 'ce_full_s42' -> 'ce_full_s42'."""
    path = path.strip().rstrip("/")
    if path.startswith(RUNS_DIR + "/"):
        path = path[len(RUNS_DIR) + 1:]
    return path.lstrip("/")


def _select_snapshots(rel, snapshot_dirs, spec):
    """Which snapshots/step_XXXXXX folders to download. spec: "" (none), "all", "epochs",
    "every:K" (every K-th snapshot, plus the last), or a comma list of steps like "320,636"."""
    import json
    steps = sorted(snapshot_dirs)
    spec = (spec or "").strip().lower()
    if not spec or spec == "none":
        return []
    if spec == "all":
        return steps
    if spec == "epochs":
        chosen = []
        for step in steps:
            buf = io.BytesIO()
            try:
                runs.read_file_into_fileobj(f"{rel}/snapshots/step_{step:06d}/snapshot_info.json", buf)
            except Exception:
                continue  # snapshots saved before snapshot_info.json existed
            if json.loads(buf.getvalue() or b"{}").get("end_of_epoch"):
                chosen.append(step)
        return chosen
    if spec.startswith("every:"):
        k = int(spec.split(":", 1)[1])
        if k < 1:
            raise SystemExit("every:K needs K >= 1")
        return sorted(set(steps[k - 1::k]) | ({steps[-1]} if steps else set()))
    try:
        wanted = {int(x) for x in spec.split(",") if x.strip()}
    except ValueError:
        raise SystemExit(f"--snapshots must be all, epochs, every:K or steps like 320,636 (got {spec!r})")
    missing = sorted(wanted - set(steps))
    if missing:
        print(f"No snapshots at steps {missing}; available: {steps}")
    return sorted(wanted & set(steps))


def download_run(run, snapshots=""):
    """Copy one run folder from the Volume to outputs/<run>/ on this machine (overwrites older copies).

    snapshots/ is skipped unless chosen with `snapshots` (see _select_snapshots). Half-written
    checkpoint.tmp/ and checkpoint.old/ folders are always skipped.
    """
    import re
    from pathlib import Path
    from modal.volume import FileEntryType

    rel = _volume_rel(run)
    if not rel:
        raise SystemExit("Name the run folder to download, e.g. ce_full_s42")
    try:
        entries = runs.listdir(rel, recursive=True)
    except Exception as exc:
        raise SystemExit(f"Could not list {rel!r} in volume medcal-runs ({exc}). "
                         "See what exists with: modal volume ls medcal-runs")
    files = [e for e in entries if e.type == FileEntryType.FILE
             and "/checkpoint.tmp/" not in "/" + e.path and "/checkpoint.old/" not in "/" + e.path]
    snap_re = re.compile(re.escape(rel) + r"/snapshots/step_(\d+)/")
    snapshot_dirs = {int(m.group(1)) for e in files if (m := snap_re.match(e.path))}
    keep = set(_select_snapshots(rel, snapshot_dirs, snapshots))
    files = [e for e in files if not (m := snap_re.match(e.path)) or int(m.group(1)) in keep]
    if not files:
        raise SystemExit(f"No files found under {rel!r} in volume medcal-runs")
    total = 0
    for e in files:
        dest = Path(LOCAL_OUTPUTS) / e.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with open(part, "wb") as f:
            runs.read_file_into_fileobj(e.path, f)
        part.replace(dest)
        total += e.size
    print(f"Downloaded {len(files)} files ({total / 1e6:.1f} MB) to {Path(LOCAL_OUTPUTS) / rel}/")
    if snapshot_dirs:
        print(f"  snapshots on Modal: {len(snapshot_dirs)} (steps {min(snapshot_dirs)}-{max(snapshot_dirs)}); "
              f"downloaded: {sorted(keep) if keep else 'none'}"
              + ("" if keep else "  -> add --snapshots epochs | every:K | all | 320,636"))


@app.local_entrypoint()
def main(task: str, args: str = "", snapshots: str = ""):
    """Validate on your machine before anything is launched, run the job remotely, then download its outputs."""
    argv = shlex.split(args)
    if task == "train":
        _check_paths(argv, "--out-dir")
        if "--resume" not in argv:
            print("Note: without --resume, re-running this command after a crash will refuse to start "
                  "(the checkpoint already exists). Add --resume for long runs.")
        train.remote(args)
        download_run(argv[argv.index("--out-dir") + 1], snapshots)
    elif task == "evaluate":
        _check_paths(argv, "--output-dir")
        evaluate.remote(args)
        download_run(argv[argv.index("--output-dir") + 1], snapshots)
    elif task == "download":
        download_run(args, snapshots)
    else:
        raise SystemExit("--task must be train, evaluate or download")
