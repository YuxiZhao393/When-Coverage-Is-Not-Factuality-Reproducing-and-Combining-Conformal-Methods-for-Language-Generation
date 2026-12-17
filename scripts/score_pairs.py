"""Optional new STS/NLI forward passes; never invoked by CPU reproduction.

Outputs go to a new directory. Existing published signal caches are read-only.
New framework/device versions can change floating-point values and decisions.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from conformal_study.io import ROOT, read, save


def conu_pairs(rows, kind):
    """生成短回答 QA 的去重输入，返回 (问题, 文本A, 文本B) 列表。

    rows 来自 conu/responses。STS 只比较上三角并补参考比较，NLI 计算两个方向。
    """
    pairs = {}
    for row in rows:
        q, answers = row["question"], row["sampled"]
        for i, a in enumerate(answers):
            for b in answers[i + 1 :]:
                pairs[q, a, b] = None
                if kind == "nli":
                    pairs[q, b, a] = None
            if kind == "sts":
                # 正确性代理单独计算，参考答案放在前面。
                pairs[q, row["answer"], a] = None
    return list(pairs)


def conu_matrices(rows, kind, pairs, values):
    """把配对分数还原成题数×10×10矩阵和题数×10的参考分数。

    values 在 STS 时为一维分数，在 NLI 时为按 C/N/E 排列的三列概率。
    重复文本共享推理结果，保留各自的采样位置。对角关系按原协议设为1。
    """
    sts = kind == "sts"
    lookup = dict(zip(pairs, values if sts else values.argmax(1), strict=True))
    size = len(rows[0]["sampled"])
    matrix = np.stack([np.eye(size, dtype=float if sts else bool) for _ in rows])
    entailment = matrix.copy() if not sts else None
    references = []
    for n, row in enumerate(rows):
        q, answers = row["question"], row["sampled"]
        if sts:
            references.append([lookup[q, row["answer"], a] for a in answers])
        for i, a in enumerate(answers):
            for j in range(i + 1, size):
                b = answers[j]
                forward = lookup[q, a, b]
                if sts:
                    matrix[n, i, j] = matrix[n, j, i] = forward
                else:
                    reverse = lookup[q, b, a]
                    # SAR 允许中性，AP-NLI 需要两个方向都为蕴含。
                    matrix[n, i, j] = matrix[n, j, i] = forward != 0 and reverse != 0
                    entailment[n, i, j] = entailment[n, j, i] = forward == reverse == 2
    if sts:
        return dict(sts=matrix, reference=np.asarray(references))
    return dict(noncontradiction=matrix, entailment=entailment)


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
    parser.add_argument(
        "--conu",
        action="store_true",
        help="Score the Part 1 QA pools instead of Part 4",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Prepared root or standalone probe directory",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    prepared = (args.output / "data/combination/responses.json.gz").is_file()
    root = args.output if prepared else ROOT
    base = root / "data" / ("conu" if args.conu else "combination")
    if args.conu:
        rows = read(base / "responses.json.gz")
        source = conu_pairs(rows, args.kind)
    else:
        source = read(base / f"{args.kind}_pairs.json.gz")
    selected = source[: args.limit]
    inputs = (
        [(q + " " + a, q + " " + b) for q, a, b in selected]
        if args.conu or args.kind == "sts"
        else selected
    )
    start = time.perf_counter()
    if args.kind == "sts":
        from sentence_transformers import CrossEncoder

        model_id = args.model or (
            "cross-encoder/stsb-distilroberta-base"
            if args.conu
            else "cross-encoder/stsb-roberta-large"
        )
        model = CrossEncoder(model_id, num_labels=1, device=args.device)
        values = np.asarray(
            model.predict(inputs, batch_size=32, show_progress_bar=True)
        ).reshape(-1)
        field = "scores"
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_id = args.model or "microsoft/deberta-large-mnli"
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
                batch = inputs[offset : offset + 24]
                # Part 1 沿用 SAR 的字面量分隔符。Part 4 用 tokenizer 的双文本接口。
                first, second = zip(*batch)
                if args.conu:
                    first, second = [a + " [SEP] " + b for a, b in batch], None
                encoded = tokenizer(
                    list(first),
                    list(second) if second is not None else None,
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
    tag = ("conu_" if args.conu else "combination_") + args.kind
    # 只有完整前向才能替换工作副本中的信号。小样本检查单独保存。
    if prepared and args.limit is None:
        if args.conu:
            path = base / "semantic_signals.npz"
            with np.load(path, allow_pickle=False) as original:
                signals = dict(original)
            signals.update(conu_matrices(rows, args.kind, source, values))
        else:
            path = base / f"{args.kind}_{field}.npz"
            signals = {field: values}
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **signals)
        temporary.replace(path)
    else:
        name = tag if prepared or args.conu else args.kind
        np.savez_compressed(args.output / (name + "_signals.npz"), **{field: values})
    save(
        args.output
        / (
            tag + ("_probe" if args.limit else "") + "_metadata.json"
            if prepared or args.conu
            else "metadata.json"
        ),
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
