"""Prepare an isolated input tree for optional rescoring on the paper cohort."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from conformal_study.io import ROOT, csv_read, read


def write_cache(path, value):
    """把列表或字典压缩成下游 read() 直接读取的 JSON，保留文本和位置顺序。"""
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def breakdown(record):
    """按 Jiang 缓存格式解析已有拆分结果。列表形式的 claim 取首项。"""
    reply = record["return"]
    text = (
        reply["generation"]
        if "generation" in reply
        else reply["choices"][0]["message"]["content"]
    )
    body = text[text.index("{") : text.rindex("}") + 1]
    claims = []
    for line in body.splitlines():
        if line.strip():
            item = json.loads(
                line.replace("claim:", '"claim":').replace(
                    "gpt-confidence:", '"gpt-confidence":'
                )
            )
            claim = item["claim"]
            claims.append(claim[0] if isinstance(claim, list) else claim)
    return claims


def import_jiang(folder, base):
    """用作者的两份原文件重建正式人物与图，按人物和声明文本接入复核标签。"""
    raw = read(folder / "match_raw_return.json")["breakdown"]
    graphs = read(
        folder / "factscore_gpt-3.5-turbo_bipartite_sc_5samples_4matches.json"
    )
    records = {
        g["wiki_title"]: (g, replies) for g, replies in zip(graphs, raw, strict=True)
    }
    review = {
        (r["entity"], r["claim"]): r["reviewed_label"]
        for r in csv_read(base.parent / "labels/claim_review.csv")
    }
    split = read(base / "split.json")
    rows, edges = {}, {}
    for name in split["calibration"] + split["test"]:
        g, replies = records[name]
        main, *aux = map(breakdown, replies)
        if main != g["most_likely_breakdown"] or len(aux) != 4:
            raise ValueError(f"Claim alignment failed for {name}")
        labels = {
            item["claim"]: item["gpt_annotation_result"] for item in g["pointwise_dict"]
        }
        rows[name] = dict(
            prompt=g["prompt"],
            main_response=g["most_likely_generation"],
            auxiliary=g["more_generations"][:4],
            auxiliary_claims=aux,
            claims=[
                dict(text=c, original_label=labels[c], label=review[name, c])
                for c in main
            ],
        )
        edges[name] = dict(claims=g["breakdown"], edges=g["sc_match_4samples"])
    write_cache(base / "responses.json.gz", rows)
    write_cache(base / "graphs.json.gz", edges)


def rebuild_pairs(base):
    """从文本重新构造配对。按文本键对齐原始分数，避免排序变化造成错配。"""
    sts, nli, locations = {}, {}, {}
    for name, row in read(base / "responses.json.gz").items():
        locations[name] = []
        for claim in row["claims"]:
            c = claim["text"]
            groups = []
            for paragraph, batch in zip(
                row["auxiliary"], row["auxiliary_claims"], strict=True
            ):
                # 整篇、单向、双向消融共享同一份有方向的 NLI 输入表。
                nli[paragraph, c] = None
                indices = []
                for a in batch:
                    nli[a, c] = nli[c, a] = None
                    indices.append(sts.setdefault((row["prompt"], c, a), len(sts)))
                groups.append(indices)
            # 四个列表分别指向四篇回答。重复文本可以共享分数，仍各占一票。
            locations[name].append(groups)
    for kind, pairs, field in [("sts", sts, "scores"), ("nli", nli, "probabilities")]:
        path = base / f"{kind}_pairs.json.gz"
        old = {tuple(pair): i for i, pair in enumerate(read(path))}
        if old.keys() != pairs.keys():
            raise ValueError(f"{kind} texts differ from the frozen cohort")
        signal = base / f"{kind}_{field}.npz"
        with np.load(signal, allow_pickle=False) as cache:
            values = cache[field][[old[p] for p in pairs]]
        write_cache(path, list(pairs))
        np.savez_compressed(signal, **{field: values})
        print(kind, len(pairs))
    write_cache(base / "sts_locations.json.gz", locations)


def main():
    """建立独立的 --root。复用正式划分、噪声和未选择重算的模型信号。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--jiang", type=Path, help="Directory containing both pinned Jiang JSON files"
    )
    parser.add_argument(
        "--official-cf", type=Path, help="Author factscore_subclaims_with_scores.jsonl"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if ROOT / "data" in out.parents:
        parser.error("Choose an output outside the published data")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT / "configs", out / "configs")
    shutil.copytree(ROOT / "data", out / "data")
    base = out / "data/combination"
    if args.jiang:
        import_jiang(args.jiang, base)
    if args.official_cf:
        # 官方文件虽以 jsonl 结尾，实际是含 data 数组的单个 JSON 对象。
        rows = [
            dict(
                id=str(i),
                prompt=r["prompt"],
                claims=[
                    dict(
                        text=c["subclaim"],
                        label=c["annotation"],
                        confidence=c["gpt-score"],
                        frequency=c["frequency-score"],
                        noise=c["noise"],
                    )
                    for c in r["claims"]
                ],
            )
            for i, r in enumerate(read(args.official_cf)["data"])
        ]
        path = out / "data/cf_official/claims.json.gz"
        write_cache(path, rows)
    rebuild_pairs(base)


if __name__ == "__main__":
    main()
