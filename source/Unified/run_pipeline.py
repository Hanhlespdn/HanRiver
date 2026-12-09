"""Execute Han River in a fresh interpreter and return only a small JSON result."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
import warnings
import hashlib
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--environment-report", required=True)
    args = parser.parse_args()
    result_path = Path(args.result)
    code_dir = Path(__file__).resolve().parent
    # -I intentionally removes script-directory/PYTHONPATH from sys.path.
    # Add only the directory containing this notebook's audited source modules.
    sys.path.insert(0, str(code_dir))
    os.environ["MPLBACKEND"] = "Agg"
    warnings.filterwarnings(
        "ignore", message=r"`sklearn\.utils\.parallel\.delayed` should be used.*",
        category=UserWarning,
    )
    lock_stream = None
    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        # A local OS lock also prevents an orphaned worker from colliding with
        # a second launch after the notebook kernel itself has restarted.
        import fcntl
        lock_dir = Path(args.assets) / "worker_locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_key = hashlib.sha256(str(Path(config["output_root"]).resolve()).encode()).hexdigest()[:20]
        lock_stream = (lock_dir / f"{lock_key}.lock").open("a+")
        try:
            fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Một tiến trình Han River khác đang dùng thư mục kết quả này trong runtime hiện tại.") from exc
        lock_stream.seek(0)
        lock_stream.truncate()
        lock_stream.write(str(os.getpid()))
        lock_stream.flush()
        import hanriver_v14 as pipeline
        result = pipeline.run(config)
        run_dir = Path(result["run_dir"])
        audit_dir = run_dir / "00_Audit"
        audit_code = audit_dir / "Code"
        audit_code.mkdir(parents=True, exist_ok=True)
        for source in sorted(code_dir.glob("*.py")):
            shutil.copyfile(source, audit_code / source.name)
        for source in sorted(Path(args.assets).glob("*.json")):
            # Per-launch config/result files live in a subdirectory, so only
            # static provenance/embedded-source manifests are copied here.
            shutil.copyfile(source, audit_dir / source.name)
        environment_report = Path(args.environment_report)
        if environment_report.is_file():
            shutil.copyfile(environment_report, audit_dir / "Environment_verified.json")
        write_json(result_path, {
            "status": result["status"], "run_dir": str(run_dir),
            "years": result.get("years", sorted(config.get("years", []))),
            "signature": result.get("signature"),
        })
        return 0
    except Exception as exc:
        write_json(result_path, {"status": "failed", "error": str(exc),
                                 "exception_type": type(exc).__name__})
        traceback.print_exc()
        return 1
    finally:
        if lock_stream is not None:
            lock_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
