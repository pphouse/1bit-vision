"""
Phase 1-1: Bonsai 1.7Bの動作確認とベンチマーク
"""

import time
import json
from pathlib import Path
from typing import Dict, Any

try:
    from mlx_lm import load, generate
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    print("Warning: mlx_lm not available. Install with: pip install mlx-lm")


def benchmark_bonsai(
    model_name: str = "prism-ml/Bonsai-1.7B-mlx-1bit",
    prompt: str = "Describe what you see: a red button labeled Submit on a white background.",
    max_tokens: int = 128,
    num_runs: int = 3
) -> Dict[str, Any]:
    """
    Bonsai 1.7Bのベンチマークを実行

    Args:
        model_name: モデル名
        prompt: テストプロンプト
        max_tokens: 最大生成トークン数
        num_runs: 計測回数

    Returns:
        ベンチマーク結果
    """
    if not MLX_AVAILABLE:
        return {
            "error": "mlx_lm not available",
            "model_name": model_name
        }

    print(f"Loading model: {model_name}")
    try:
        model, tokenizer = load(model_name)
    except Exception as e:
        return {
            "error": str(e),
            "model_name": model_name
        }

    results = {
        "model_name": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "num_runs": num_runs,
        "runs": []
    }

    for i in range(num_runs):
        print(f"Run {i + 1}/{num_runs}...")

        start_time = time.time()
        response = generate(
            model, tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
        )
        elapsed = time.time() - start_time

        # トークン数をカウント
        output_tokens = len(tokenizer.encode(response))
        tokens_per_sec = output_tokens / elapsed if elapsed > 0 else 0

        run_result = {
            "elapsed_sec": elapsed,
            "output_tokens": output_tokens,
            "tokens_per_sec": tokens_per_sec,
            "response_preview": response[:200] + "..." if len(response) > 200 else response
        }
        results["runs"].append(run_result)
        print(f"  {tokens_per_sec:.2f} tok/s, {elapsed:.2f}s")

    # 平均を計算
    avg_tps = sum(r["tokens_per_sec"] for r in results["runs"]) / num_runs
    avg_elapsed = sum(r["elapsed_sec"] for r in results["runs"]) / num_runs
    results["avg_tokens_per_sec"] = avg_tps
    results["avg_elapsed_sec"] = avg_elapsed

    print(f"\nAverage: {avg_tps:.2f} tok/s")
    return results


def main():
    """Phase 1-1のメイン実行"""
    output_dir = Path("experiments/phase1")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("Phase 1-1: Bonsai 1.7B Benchmark")
    print("=" * 50)

    # ベンチマーク実行
    results = benchmark_bonsai()

    # 結果を保存
    output_path = output_dir / "bonsai_bench.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    return results


if __name__ == "__main__":
    main()
