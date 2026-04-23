#!/usr/bin/env python3
"""
Driver Drowsiness Detection System — entry point.

Steps:
  1. python main.py download          # pull HuggingFace dataset
  2. python main.py preprocess        # build train/val splits
  3. python main.py train             # fine-tune ViT
  4. python main.py run               # live webcam
  5. python main.py test              # run pytest suite
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def cmd_download():
    from data.download import download
    download()


def cmd_preprocess():
    from data.preprocess import preprocess
    preprocess()


def cmd_train():
    from train.train import train
    train()


def cmd_run(source, device):
    from inference.run import run
    run(source=source, device=device)


def cmd_test():
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection System")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="Download HuggingFace dataset")
    sub.add_parser("preprocess", help="Build train/val splits")
    sub.add_parser("train", help="Fine-tune ViT classifier")

    run_p = sub.add_parser("run", help="Live webcam inference")
    run_p.add_argument("--source", default="0", help="Webcam index or video path")
    run_p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])

    sub.add_parser("test", help="Run test suite")

    args = parser.parse_args()

    if args.command == "download":
        cmd_download()
    elif args.command == "preprocess":
        cmd_preprocess()
    elif args.command == "train":
        cmd_train()
    elif args.command == "run":
        source = args.source if not args.source.isdigit() else int(args.source)
        cmd_run(source=source, device=args.device)
    elif args.command == "test":
        cmd_test()


if __name__ == "__main__":
    main()
