#!/bin/bash
# 全Phase一括実行スクリプト

set -e

echo "=============================================="
echo "1bit-vision: Full Pipeline Execution"
echo "=============================================="

# 作業ディレクトリ設定
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 環境確認
if [ ! -d ".venv" ]; then
    echo "Virtual environment not found. Running setup..."
    ./scripts/setup.sh
fi

source .venv/bin/activate

echo ""
echo "=============================================="
echo "Phase 1: Bonsai Benchmark"
echo "=============================================="
python src/phase1_bonsai.py || echo "Bonsai benchmark skipped (mlx-lm not available)"

echo ""
echo "=============================================="
echo "Phase 2: ViT Classification Training"
echo "=============================================="
# FP32ベースライン
python src/train/train_cls.py --model fp32 --epochs 100

# 1bit版（mean）
python src/train/train_cls.py --model 1bit_mean --epochs 100

# 1bit版（median）
python src/train/train_cls.py --model 1bit_median --epochs 100

echo ""
echo "=============================================="
echo "Phase 3: Detection Training"
echo "=============================================="
# FP32
python src/train/train_det.py --model fp32 --epochs 50

# 1bit版
python src/train/train_det.py --model 1bit_mean --epochs 50

echo ""
echo "=============================================="
echo "Phase 4: OCR Training"
echo "=============================================="
# FP32エンコーダ + FP32デコーダ
python src/train/train_ocr.py --encoder fp32 --decoder fp32 --epochs 80

# 1bitエンコーダ + FP32デコーダ
python src/train/train_ocr.py --encoder 1bit_mean --decoder fp32 --epochs 80

# 1bitエンコーダ + 1bitデコーダ
python src/train/train_ocr.py --encoder 1bit_mean --decoder 1bit --epochs 80

echo ""
echo "=============================================="
echo "Phase 5: E2E Pipeline Demo"
echo "=============================================="
python src/demo/pipeline.py

echo ""
echo "=============================================="
echo "All phases completed!"
echo "Results saved in experiments/"
echo "=============================================="
