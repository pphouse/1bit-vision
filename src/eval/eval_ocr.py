"""Phase 4: OCR評価スクリプト"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.synth_ocr import get_ocr_loaders, compute_cer, indices_to_text, SOS_IDX, EOS_IDX
from src.train.utils import get_device, save_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--encoder", type=str, default="fp32",
                        choices=["fp32", "1bit_mean", "1bit_median"])
    parser.add_argument("--decoder", type=str, default="fp32",
                        choices=["fp32", "1bit"])
    args = parser.parse_args()

    device = get_device()

    # モデルロード
    from src.train.train_ocr import create_ocr_model
    model = create_ocr_model(encoder_type=args.encoder, decoder_type=args.decoder)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # データローダー
    _, val_loader = get_ocr_loaders(batch_size=32, val_samples=5000)

    # 評価
    total_cer = 0
    exact_match = 0
    total = 0

    with torch.no_grad():
        for images, labels, texts in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)

            generated = model.generate(images, sos_idx=SOS_IDX, eos_idx=EOS_IDX)

            for pred, gt in zip(generated, texts):
                pred_text = indices_to_text(pred)
                total_cer += compute_cer(pred_text, gt)
                if pred_text == gt:
                    exact_match += 1
                total += 1

    results = {
        "encoder": args.encoder,
        "decoder": args.decoder,
        "checkpoint": args.checkpoint,
        "CER": total_cer / total,
        "exact_match": exact_match / total
    }

    print(f"CER: {results['CER']:.4f}")
    print(f"Exact Match: {results['exact_match']:.4f}")

    output_dir = Path("experiments/phase4")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(results, output_dir / f"eval_enc{args.encoder}_dec{args.decoder}.json")


if __name__ == "__main__":
    main()
