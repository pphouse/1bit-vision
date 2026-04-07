# 1-bit Vision: M1 Mac向け1bit量子化画像認識実験

Computer Useエージェントの「目」を1bit量子化で実現するための段階的実験。
全工程をM1 Mac（8〜16GB RAM、CUDA不可）で完結させる。

## 最終ゴール

**1bitモデルだけで「スクリーンショット → UI認識 → アクション判断」のパイプラインを動かす**

## 実験Phase

| Phase | 内容 | 目標 |
|-------|------|------|
| Phase 1 | 環境構築とベースライン | Bonsai動作確認、ViT-Tiny FP32学習 |
| Phase 2 | ViTの1.58bit量子化学習 | CIFAR-10で精度比較 |
| Phase 3 | 簡易物体検出 | mIoU 0.65以上 |
| Phase 4 | OCR | CER 10%以下 |
| Phase 5 | Computer Use統合デモ | E2E成功率 50%以上 |

## セットアップ

```bash
# 環境構築
./scripts/setup.sh

# または手動で
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 実行

```bash
# 全Phase一括実行
./scripts/run_all.sh

# または各Phase個別に実行
python src/train/train_cls.py      # Phase 2
python src/train/train_det.py      # Phase 3
python src/train/train_ocr.py      # Phase 4
python src/demo/pipeline.py        # Phase 5
```

## ディレクトリ構成

```
1bit-vision/
├── src/
│   ├── bitlinear.py          # BitLinear層の実装
│   ├── models/               # モデル定義
│   ├── data/                 # データセット生成
│   ├── train/                # 学習スクリプト
│   ├── eval/                 # 評価スクリプト
│   └── demo/                 # 統合デモ
├── experiments/              # 実験結果
├── checkpoints/              # モデルチェックポイント
└── scripts/                  # ユーティリティスクリプト
```

## 環境要件

- Python 3.10+
- M1/M2 Mac (MPSバックエンド使用)
- 8GB+ RAM

## ライセンス

MIT License
