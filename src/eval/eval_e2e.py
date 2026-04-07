"""Phase 5: E2E評価スクリプト"""

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.demo.pipeline import main as run_pipeline_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector_checkpoint", type=str, default=None)
    parser.add_argument("--ocr_checkpoint", type=str, default=None)
    args = parser.parse_args()

    # パイプラインデモ実行
    results = run_pipeline_demo()

    print(f"\nE2E Accuracy: {results.get('e2e_accuracy', 0):.2%}")


if __name__ == "__main__":
    main()
