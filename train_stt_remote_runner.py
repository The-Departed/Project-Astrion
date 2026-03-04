from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Robust STT trainer launcher with checkpoint resume and auto-restart."
    )
    parser.add_argument(
        "--project_root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root directory (default: folder of this file)",
    )
    parser.add_argument(
        "--python_exe",
        type=str,
        default=sys.executable,
        help="Python executable to use for training",
    )
    parser.add_argument(
        "--train_script",
        type=Path,
        default=Path("src/speech/stt/train_stt.py"),
        help="Path to train_stt.py (relative to project_root or absolute)",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data/LJSpeech-1.1"),
        help="Path to LJSpeech-1.1 folder (relative to project_root or absolute)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/speech/stt/stt_model.pt"),
        help="Checkpoint/model output path (relative to project_root or absolute)",
    )
    parser.add_argument(
        "--log_file",
        type=Path,
        default=Path("stt_training_gpu.log"),
        help="Log file path (relative to project_root or absolute)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--retry_delay", type=int, default=5, help="Seconds before restart")
    parser.add_argument(
        "--max_restarts",
        type=int,
        default=-1,
        help="Max restart attempts after failure (-1 = unlimited)",
    )
    parser.add_argument(
        "--require_cuda",
        action="store_true",
        default=True,
        help="Require CUDA GPU before starting (default: enabled)",
    )
    return parser


def resolve_path(path_value: Path, project_root: Path) -> Path:
    return path_value if path_value.is_absolute() else (project_root / path_value)


def check_cuda_requirement(require_cuda: bool) -> None:
    if not require_cuda:
        return
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "CUDA check failed because PyTorch is not importable in this environment."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU-only training is required.")



def main() -> int:
    args = build_parser().parse_args()

    project_root = args.project_root.resolve()
    train_script = resolve_path(args.train_script, project_root).resolve()
    data_dir = resolve_path(args.data_dir, project_root).resolve()
    output = resolve_path(args.output, project_root).resolve()
    log_file = resolve_path(args.log_file, project_root).resolve()

    if not train_script.exists():
        print(f"ERROR: train script not found: {train_script}")
        return 1
    if not data_dir.exists():
        print(f"ERROR: data directory not found: {data_dir}")
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        check_cuda_requirement(args.require_cuda)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}")
        return 1

    restart_count = 0

    while True:
        cmd = [
            args.python_exe,
            "-u",
            str(train_script),
            "--data_dir",
            str(data_dir),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--num_workers",
            str(args.num_workers),
            "--output",
            str(output),
        ]

        if output.exists():
            cmd.extend(["--resume", str(output)])

        print("\n=== STT Training Launch ===")
        print(f"Project root : {project_root}")
        print(f"Train script : {train_script}")
        print(f"Data dir     : {data_dir}")
        print(f"Checkpoint   : {output}")
        print(f"Log file     : {log_file}")
        print(f"Restart #{restart_count}")
        print(f"Command      : {' '.join(cmd)}")
        print("===========================\n")

        with log_file.open("a", encoding="utf-8") as logf:
            logf.write("\n=== STT Training Launch ===\n")
            logf.write(f"Restart #{restart_count}\n")
            logf.write(f"Command: {' '.join(cmd)}\n")
            logf.flush()

            process = subprocess.Popen(
                cmd,
                cwd=str(project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                logf.write(line)

            return_code = process.wait()

        if return_code == 0:
            print("\nTraining finished successfully.")
            return 0

        restart_count += 1
        print(f"\nTraining stopped with exit code {return_code}.")

        if args.max_restarts >= 0 and restart_count > args.max_restarts:
            print("Max restarts reached. Exiting.")
            return return_code

        print(f"Retrying in {args.retry_delay} seconds...\n")
        time.sleep(args.retry_delay)


if __name__ == "__main__":
    raise SystemExit(main())
