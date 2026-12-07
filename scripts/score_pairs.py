"""Optional new STS/NLI forward passes; never invoked by CPU reproduction.

Outputs go to a new directory. Existing published signal caches are read-only.
New framework/device versions can change floating-point values and decisions.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from conformal_study.io import ROOT, read, save


def main():
    """Explicitly run optional new STS/NLI inference into a new directory.

    --kind决定模型任务；--model可用本地路径或HF标识；--limit仅用于小样本接口检查。
    STS输入为同一问题前缀的声明对；NLI以前提/假设顺序计算，并统一输出C/N/E列。
    只有执行本脚本才加载模型；不会覆盖发布缓存，也不调用LLM API。
    新版本/设备的浮点差异与限长截断可能改变结果，不能承诺原缓存逐位相同。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["sts", "nli"], required=True)
    parser.add_argument(
        "--model", help="Local model directory or Hugging Face model identifier"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional small inference probe; not a complete reproduction",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    base = ROOT / "data/combination"
    start = time.perf_counter()
    if args.kind == "sts":
        from sentence_transformers import CrossEncoder

        model_id = args.model or "cross-encoder/stsb-roberta-large"
        source = read(base / "sts_pairs.json.gz")
        selected = source[: args.limit] if args.limit else source
        inputs = [(q + " " + c, q + " " + a) for q, c, a in selected]
        model = CrossEncoder(model_id, num_labels=1, device=args.device)
        values = np.asarray(
            model.predict(inputs, batch_size=32, show_progress_bar=True)
        ).reshape(-1)
        field = "scores"
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_id = args.model or "microsoft/deberta-large-mnli"
        source = read(base / "nli_pairs.json.gz")
        selected = source[: args.limit] if args.limit else source
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = (
            AutoModelForSequenceClassification.from_pretrained(model_id)
            .to(args.device)
            .eval()
        )
        labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
        # Known DeBERTa-MNLI defaults are C,N,E; other checkpoints must expose labels.
        order = [
            labels.get(n, i)
            for i, n in enumerate(["contradiction", "neutral", "entailment"])
        ]
        if (
            not all(n in labels for n in ["contradiction", "neutral", "entailment"])
            and model_id != "microsoft/deberta-large-mnli"
        ):
            raise ValueError(
                "The checkpoint must identify contradiction, neutral and entailment classes"
            )
        chunks = []
        with torch.inference_mode():
            for offset in range(0, len(selected), 24):
                batch = selected[offset : offset + 24]
                encoded = tokenizer(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(args.device)
                chunks.append(
                    torch.softmax(model(**encoded).logits, dim=-1)[:, order]
                    .cpu()
                    .numpy()
                )
        values = np.concatenate(chunks)
        field = "probabilities"
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite model output")
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / (args.kind + "_signals.npz"), **{field: values})
    save(
        args.output / "metadata.json",
        dict(
            kind=args.kind,
            model=model_id,
            device=args.device,
            pairs=len(selected),
            complete=len(selected) == len(source),
            input_sha256=hashlib.sha256(
                json.dumps(selected, ensure_ascii=False).encode()
            ).hexdigest(),
            elapsed_seconds=time.perf_counter() - start,
            new_model_forward_passes=True,
            new_LLM_API_calls=0,
            note="New inference, not guaranteed bitwise identical to the published cache.",
        ),
    )


if __name__ == "__main__":
    main()
