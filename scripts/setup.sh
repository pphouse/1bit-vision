#!/bin/bash
# 環境構築スクリプト

set -e

echo "=== 1bit-vision 環境構築 ==="

# Python仮想環境の作成
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# 仮想環境のアクティベート
source .venv/bin/activate

# 依存パッケージのインストール
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# PrismMLのMLXフォーク（必要な場合）
# pip install git+https://github.com/PrismML-Eng/mlx.git@prism

echo "=== Setup complete ==="
echo "Run: source .venv/bin/activate"
