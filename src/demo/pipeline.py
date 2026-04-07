"""
Phase 5: Computer Use統合パイプライン
1bitモデルだけで「スクリーンショット → UI認識 → アクション判断」
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.synth_ui import SyntheticUIDataset, UI_TEMPLATES
from src.data.synth_ocr import indices_to_text, SOS_IDX, EOS_IDX


# Bonsai LLM関連（オプション）
try:
    from mlx_lm import load, generate
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False


class UIDetector:
    """UI要素検出器（Phase 3モデル使用）"""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        canvas_size: int = 64
    ):
        self.model = model
        self.device = device
        self.canvas_size = canvas_size
        self.model.eval()

        # UI要素クラス（簡易版）
        self.classes = ["button", "input", "label", "icon", "text",
                        "checkbox", "radio", "dropdown", "slider", "other"]

    @torch.no_grad()
    def detect(self, image: torch.Tensor) -> List[Dict[str, Any]]:
        """
        UI要素を検出

        Args:
            image: 入力画像 (3, H, W) または (B, 3, H, W)

        Returns:
            検出されたUI要素のリスト
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        # 64x64にリサイズ（簡易版）
        from torch.nn.functional import interpolate
        image_resized = interpolate(image, size=(self.canvas_size, self.canvas_size), mode="bilinear")

        outputs = self.model(image_resized)

        # 結果を解析
        detections = []
        logits = outputs["logits"]
        bboxes = outputs["bbox"]

        for i in range(image.size(0)):
            cls_idx = logits[i].argmax().item()
            bbox = bboxes[i].cpu().numpy()

            # 元の画像サイズにスケール
            h, w = image.shape[2], image.shape[3]
            x_min = int(bbox[0] * w)
            y_min = int(bbox[1] * h)
            x_max = int(bbox[2] * w)
            y_max = int(bbox[3] * h)

            detections.append({
                "class": self.classes[cls_idx] if cls_idx < len(self.classes) else "unknown",
                "confidence": torch.softmax(logits[i], dim=0)[cls_idx].item(),
                "bbox": [x_min, y_min, x_max, y_max],
                "center": [(x_min + x_max) // 2, (y_min + y_max) // 2]
            })

        return detections


class OCRRecognizer:
    """OCR認識器（Phase 4モデル使用）"""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        img_width: int = 128,
        img_height: int = 32
    ):
        self.model = model
        self.device = device
        self.img_width = img_width
        self.img_height = img_height
        self.model.eval()

    @torch.no_grad()
    def recognize(self, image: torch.Tensor) -> str:
        """
        テキストを認識

        Args:
            image: 入力画像 (3, H, W)

        Returns:
            認識されたテキスト
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)

        # 128x32にリサイズ
        from torch.nn.functional import interpolate
        image_resized = interpolate(image, size=(self.img_height, self.img_width), mode="bilinear")

        # 推論
        generated = self.model.generate(image_resized, sos_idx=SOS_IDX, eos_idx=EOS_IDX)
        text = indices_to_text(generated[0])

        return text


class ActionPredictor:
    """アクション予測器（Bonsai LLM使用）"""

    def __init__(self, model_name: str = "prism-ml/Bonsai-1.7B-mlx-1bit"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None

        if MLX_AVAILABLE:
            try:
                self.model, self.tokenizer = load(model_name)
            except Exception as e:
                print(f"Warning: Could not load Bonsai model: {e}")

    def predict(
        self,
        ui_elements: List[Dict[str, Any]],
        instruction: str
    ) -> Dict[str, Any]:
        """
        次のアクションを予測

        Args:
            ui_elements: 検出されたUI要素
            instruction: ユーザー指示

        Returns:
            アクション（{"action": "click"|"type", "target": str, "x": int, "y": int}）
        """
        # UI要素をテキスト化
        ui_text = self._format_ui_elements(ui_elements)

        # プロンプト構築
        prompt = f"""あなたはUI操作エージェントです。画面上のUI要素情報とタスク指示が与えられます。
次に実行すべきアクションをJSON形式で1つ返してください。

## UI要素
{ui_text}

## タスク
{instruction}

## 出力形式
{{"action": "click", "target": "要素名", "x": 数値, "y": 数値}}

アクション:"""

        if self.model is not None and self.tokenizer is not None:
            response = generate(
                self.model, self.tokenizer,
                prompt=prompt,
                max_tokens=100,
            )
            return self._parse_action(response, ui_elements)
        else:
            # Bonsaiなしの場合はルールベースで予測
            return self._rule_based_predict(ui_elements, instruction)

    def _format_ui_elements(self, elements: List[Dict[str, Any]]) -> str:
        """UI要素をテキスト形式に変換"""
        lines = []
        for elem in elements:
            text = elem.get("text", elem.get("class", "unknown"))
            x, y = elem.get("center", (0, 0))
            lines.append(f"- {elem.get('class', 'element')}: '{text}' at ({x}, {y})")
        return "\n".join(lines)

    def _parse_action(
        self,
        response: str,
        ui_elements: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """LLM応答をパース"""
        try:
            # JSON部分を抽出
            import re
            match = re.search(r'\{[^}]+\}', response)
            if match:
                return json.loads(match.group())
        except Exception:
            pass

        # パース失敗時はルールベース
        return self._rule_based_predict(ui_elements, "")

    def _rule_based_predict(
        self,
        ui_elements: List[Dict[str, Any]],
        instruction: str
    ) -> Dict[str, Any]:
        """ルールベースのアクション予測"""
        instruction_lower = instruction.lower()

        # 簡単なキーワードマッチング
        for elem in ui_elements:
            text = elem.get("text", "").lower()
            elem_type = elem.get("class", elem.get("type", ""))
            center = elem.get("center", [0, 0])

            # ログイン系
            if "login" in instruction_lower or "sign in" in instruction_lower:
                if "sign in" in text or "login" in text:
                    return {"action": "click", "target": elem.get("text", ""), "x": center[0], "y": center[1]}

            # 検索系
            if "search" in instruction_lower:
                if elem_type == "input" or "search" in text:
                    return {"action": "click", "target": elem.get("text", ""), "x": center[0], "y": center[1]}

            # 送信系
            if "submit" in instruction_lower or "send" in instruction_lower:
                if "submit" in text or "send" in text:
                    return {"action": "click", "target": elem.get("text", ""), "x": center[0], "y": center[1]}

            # キャンセル系
            if "cancel" in instruction_lower:
                if "cancel" in text:
                    return {"action": "click", "target": elem.get("text", ""), "x": center[0], "y": center[1]}

            # OK系
            if "ok" in instruction_lower or "confirm" in instruction_lower:
                if "ok" in text:
                    return {"action": "click", "target": elem.get("text", ""), "x": center[0], "y": center[1]}

        # デフォルト: 最初のボタンをクリック
        for elem in ui_elements:
            if elem.get("class") == "button" or elem.get("type") == "button":
                center = elem.get("center", [0, 0])
                return {"action": "click", "target": elem.get("text", ""), "x": center[0], "y": center[1]}

        return {"action": "none", "target": "", "x": 0, "y": 0}


class ComputerUsePipeline:
    """
    Computer Use統合パイプライン

    1bitモデルで以下を実行:
    1. スクリーンショット → UI要素検出
    2. UI要素のテキスト認識（OCR）
    3. タスク指示 → アクション判断
    """

    def __init__(
        self,
        detector: Optional[UIDetector] = None,
        ocr: Optional[OCRRecognizer] = None,
        action_predictor: Optional[ActionPredictor] = None
    ):
        self.detector = detector
        self.ocr = ocr
        self.action_predictor = action_predictor or ActionPredictor()

    def process(
        self,
        image: torch.Tensor,
        instruction: str,
        ground_truth_elements: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        パイプライン実行

        Args:
            image: 入力画像 (3, H, W)
            instruction: タスク指示
            ground_truth_elements: 正解UI要素（評価用）

        Returns:
            処理結果
        """
        result = {
            "instruction": instruction,
            "stages": {},
            "action": None,
            "latency": {}
        }

        # Stage 1: UI検出
        start = time.time()
        if self.detector is not None:
            detected_elements = self.detector.detect(image)
        elif ground_truth_elements is not None:
            # 検出モデルがない場合は正解を使用
            detected_elements = ground_truth_elements
        else:
            detected_elements = []
        result["stages"]["detection"] = detected_elements
        result["latency"]["detection"] = time.time() - start

        # Stage 2: OCR（簡易版 - 正解テキストを使用）
        start = time.time()
        # 実際のOCRモデルを使う場合は各要素の画像を切り出して認識
        # ここでは正解テキストを使用
        if ground_truth_elements is not None:
            for det, gt in zip(detected_elements, ground_truth_elements):
                det["text"] = gt.get("text", "")
        result["stages"]["ocr"] = detected_elements
        result["latency"]["ocr"] = time.time() - start

        # Stage 3: アクション予測
        start = time.time()
        action = self.action_predictor.predict(detected_elements, instruction)
        result["action"] = action
        result["latency"]["action"] = time.time() - start

        result["latency"]["total"] = sum(result["latency"].values())

        return result


def evaluate_pipeline(
    pipeline: ComputerUsePipeline,
    tasks: List[Dict[str, Any]],
    device: torch.device
) -> Dict[str, Any]:
    """
    パイプラインを評価

    Args:
        pipeline: 評価対象のパイプライン
        tasks: タスクリスト
        device: デバイス

    Returns:
        評価結果
    """
    results = {
        "num_tasks": len(tasks),
        "correct_actions": 0,
        "correct_targets": 0,
        "task_results": [],
        "avg_latency": {}
    }

    total_latency = {"detection": 0, "ocr": 0, "action": 0, "total": 0}

    for task in tasks:
        # UI画像生成
        template_name = task.get("template", "login")
        template_cls = UI_TEMPLATES.get(template_name)
        if template_cls is None:
            continue

        dataset = SyntheticUIDataset(num_samples=1, templates=[template_name])
        image, meta = dataset[0]

        # パイプライン実行
        result = pipeline.process(
            image=image,
            instruction=task["instruction"],
            ground_truth_elements=meta["elements"]
        )

        # 評価
        expected_action = task.get("expected_action", {})
        actual_action = result["action"]

        action_correct = actual_action.get("action") == expected_action.get("action")
        target_correct = actual_action.get("target", "").lower() == expected_action.get("target", "").lower()

        if action_correct:
            results["correct_actions"] += 1
        if target_correct:
            results["correct_targets"] += 1

        task_result = {
            "template": template_name,
            "instruction": task["instruction"],
            "expected": expected_action,
            "actual": actual_action,
            "action_correct": action_correct,
            "target_correct": target_correct,
            "latency": result["latency"]
        }
        results["task_results"].append(task_result)

        for k, v in result["latency"].items():
            total_latency[k] += v

    # 平均計算
    n = len(tasks)
    if n > 0:
        results["action_accuracy"] = results["correct_actions"] / n
        results["target_accuracy"] = results["correct_targets"] / n
        results["e2e_accuracy"] = sum(
            1 for t in results["task_results"]
            if t["action_correct"] and t["target_correct"]
        ) / n
        results["avg_latency"] = {k: v / n for k, v in total_latency.items()}

    return results


def main():
    """Phase 5 デモ実行"""
    print("=" * 50)
    print("Phase 5: Computer Use Pipeline Demo")
    print("=" * 50)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # パイプライン作成（モデルなし版 - ルールベース）
    pipeline = ComputerUsePipeline()

    # テストタスク
    tasks = [
        {
            "template": "login",
            "instruction": "Sign Inボタンをクリックしてログインして",
            "expected_action": {"action": "click", "target": "Sign In"}
        },
        {
            "template": "login",
            "instruction": "キャンセルボタンを押して",
            "expected_action": {"action": "click", "target": "Cancel"}
        },
        {
            "template": "search",
            "instruction": "検索ボタンをクリック",
            "expected_action": {"action": "click", "target": "Go"}
        },
        {
            "template": "dialog",
            "instruction": "OKを押して確認",
            "expected_action": {"action": "click", "target": "OK"}
        },
        {
            "template": "dialog",
            "instruction": "キャンセルして戻る",
            "expected_action": {"action": "click", "target": "Cancel"}
        },
        {
            "template": "form",
            "instruction": "フォームを送信",
            "expected_action": {"action": "click", "target": "Submit"}
        },
        {
            "template": "menu",
            "instruction": "Option Aを選択",
            "expected_action": {"action": "click", "target": "Option A"}
        },
    ]

    # 評価実行
    print("\nEvaluating pipeline...")
    results = evaluate_pipeline(pipeline, tasks, device)

    # 結果表示
    print(f"\n{'='*50}")
    print("Results:")
    print(f"  Tasks: {results['num_tasks']}")
    print(f"  Action Accuracy: {results.get('action_accuracy', 0):.2%}")
    print(f"  Target Accuracy: {results.get('target_accuracy', 0):.2%}")
    print(f"  E2E Accuracy: {results.get('e2e_accuracy', 0):.2%}")
    print(f"\nAverage Latency:")
    for k, v in results.get('avg_latency', {}).items():
        print(f"  {k}: {v*1000:.2f} ms")

    # 詳細結果
    print(f"\n{'='*50}")
    print("Detailed Results:")
    for i, task_result in enumerate(results["task_results"]):
        status = "O" if task_result["action_correct"] and task_result["target_correct"] else "X"
        print(f"  [{status}] {task_result['template']}: {task_result['instruction'][:40]}...")
        print(f"      Expected: {task_result['expected']}")
        print(f"      Actual: {task_result['actual']}")

    # 結果保存
    output_dir = Path("experiments/phase5")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "e2e_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to: experiments/phase5/e2e_results.json")

    return results


if __name__ == "__main__":
    main()
