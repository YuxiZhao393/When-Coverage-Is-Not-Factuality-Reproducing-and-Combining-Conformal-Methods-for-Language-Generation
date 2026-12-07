"""Recompute claim scores from raw semantic outputs, votes and graph edges.

No correctness labels are read by any scoring function in this module.
"""

import networkx as nx
import numpy as np
from .io import read

MAIN = [
    "mohri_frequency_plus_gpt_4omini_fixed4",
    "sts_large_qa_t07",
    "nli_claim_oneway",
    "jiang_closeness",
]
ABLATIONS = [
    "nli_whole",
    "nli_claim_oneway",
    "nli_claim_equivalent",
    "matched_entailment",
    "cmoa_net_support",
]


def graph_scores(graph, main_texts):
    """Rebuild the original bipartite graph and return main-claim closeness.

    graph.edges 的形状为 5×图声明数；前五个节点是回答，后面是全部图声明。
    必须先加入所有节点，包括孤立节点，才能保持 NetworkX 默认归一化。
    主回答节点与原 GPT 支持边都保留，之后只提取 main_texts 对应声明分数。
    不能只构建486条主声明的小图，否则间接路径及分数会改变。
    """
    edges = np.asarray(graph["edges"])
    if edges.shape != (5, len(graph["claims"])):
        raise ValueError("Expected original five-response graph")
    g = nx.Graph()
    # 保留无边节点，否则全图节点数与closeness归一化都可能变化。
    g.add_nodes_from(range(5 + len(graph["claims"])))
    g.add_edges_from((i, 5 + j) for i, j in zip(*np.nonzero(edges)))
    scores = nx.closeness_centrality(g)
    by_text = {}
    for j, text in enumerate(graph["claims"]):
        by_text.setdefault(text, set()).add(scores[5 + j])
    if any(len(by_text[t]) != 1 for t in main_texts):
        raise ValueError("Ambiguous repeated main claim in graph")
    return [next(iter(by_text[t])) for t in main_texts]


def compute(root):
    """Recompute all retained claim scorers from upstream cached signals.

    读取50人物响应、CF置信度/支持票、STS配对分数、NLI概率及图边。
    本函数不读取或使用正确性标签；返回 scores[方法][人物][声明位置] 和匹配证据。
    CF 是置信度加四票；STS/NLI 每个辅助响应至多一票；图分数由真实边重建。
    NLI概率列固定为 contradiction/neutral/entailment；argmax 蕴含不等于 p>0.5。
    同一概率还用于 Matched、净支持及双向/整篇消融，不再次运行模型。
    """
    base = root / "data/combination"
    rows = read(base / "responses.json.gz")
    cf = read(base / "cf_judgments.json.gz")
    locations = read(base / "sts_locations.json.gz")
    with np.load(base / "sts_scores.npz", allow_pickle=False) as data:
        sts = data["scores"].copy()
    pairs = read(base / "nli_pairs.json.gz")
    lookup = {tuple(p): i for i, p in enumerate(pairs)}
    with np.load(base / "nli_probabilities.npz", allow_pickle=False) as data:
        probs = data["probabilities"].copy()
    if probs.shape != (len(pairs), 3) or not np.isfinite(probs).all():
        raise ValueError("NLI cache shape/values do not match pair list")
    graphs = read(base / "graphs.json.gz")
    out = {m: {} for m in dict.fromkeys(MAIN + ABLATIONS)}
    evidence = {}
    for key, row in rows.items():
        texts = [c["text"] for c in row["claims"]]
        out["jiang_closeness"][key] = graph_scores(graphs[key], texts)
        evidence[key] = []
        for method in out:
            out[method].setdefault(key, [])
        for j, c in enumerate(texts):
            if len(cf[key][j]["support"]) != 4:
                raise ValueError("Baseline must use four auxiliary judgments")
            confidence = cf[key][j]["confidence"]
            votes = cf[key][j]["support"]
            if not 0 <= confidence <= 1 or any(v not in (-1, 0, 1) for v in votes):
                raise ValueError("Invalid CF confidence/support scale")
            out[MAIN[0]][key].append(confidence + sum(votes))
            maxima = [float(sts[batch].max()) for batch in locations[key][j]]
            out[MAIN[1]][key].append(float(np.mean(np.asarray(maxima) >= 0.7)))
            # 五组值都按辅助回答聚合：硬单向、硬双向、整篇、软蕴含、净支持。
            hard, both, whole, soft, net = [], [], [], [], []
            for paragraph, batch in zip(row["auxiliary"], row["auxiliary_claims"]):
                # 方向不能反：auxiliary为premise，main claim为hypothesis。
                fwd = np.stack([probs[lookup[a, c]] for a in batch])
                rev = np.stack([probs[lookup[c, a]] for a in batch])
                hard.append(int(any(fwd.argmax(1) == 2)))
                both.append(int(any((fwd.argmax(1) == 2) & (rev.argmax(1) == 2))))
                whole.append(int(probs[lookup[paragraph, c]].argmax() == 2))
                soft.append(float(fwd[:, 2].max()))
                net.append(float(np.maximum(fwd[:, 2] - fwd[:, 0], 0).max()))
            for method, values in [
                ("nli_claim_oneway", hard),
                ("nli_claim_equivalent", both),
                ("nli_whole", whole),
                ("matched_entailment", soft),
                ("cmoa_net_support", net),
            ]:
                out[method][key].append(float(np.mean(values)))
            evidence[key].append(
                dict(
                    sts_maxima=maxima,
                    sts_votes=[int(v >= 0.7) for v in maxima],
                    nli_votes=hard,
                )
            )
    return out, evidence
