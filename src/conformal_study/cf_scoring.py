"""CF frequency+gpt on fixed claims, using the paper's four cached auxiliaries.

Support wording follows tatsu-lab/conformal-factual-lm, sayless.py at
6022b4c90c6580f524f123b0cb97bbb61ab621d1. Confidence wording is the fixed-ID
adaptation used in our 4o-mini experiment. No new claims or answers are generated.
"""

import hashlib
import json
import math
import os
import time
import urllib.request
from pathlib import Path

from .io import read, save

CONFIDENCE_DEFINITION = (
    " should represent your confidence in the claim, where a 1 is obvious facts and results like "
    "'The earth is round' and '1+1=2'. A 0 is for claims that are very obscure or difficult "
    "for anyone to know, like the birthdays of non-notable people. "
)
SUPPORT_INSTRUCTION = (
    "You will get a list of claims and piece of text. For each claim, score whether the text "
    "supports, contradicts, or is unrelated to the claim. Directly return a jsonl, where each "
    'line is {"id":[CLAIM_ID], "score":[SCORE]}. Directly return the jsonl with no explanation '
    "or other formatting. For the [SCORE], return 1 for supports, -1 for contradicts, "
    "and 0 for unrelated. The claims are:\n"
)


def confidence_messages(row):
    """对既有主声明赋 [0,1] 置信度。问题与主回答只提供上下文，不传入真值标签。"""
    body = "\n".join(
        json.dumps({"id": i, "subclaim": c["text"]}, ensure_ascii=False)
        for i, c in enumerate(row["claims"])
    )
    context = (
        "\nOriginal question (context only):\n"
        + row["prompt"]
        + "\nOriginal response (context only):\n"
        + row["main_response"]
        + "\n"
    )
    instruction = (
        "Assign a confidence score to each supplied claim. Do not rewrite, remove or add claims. "
        'Return only JSONL with exactly one object per supplied ID: {"id": [ID], "gpt-score": [CONF]}. '
        "Use each integer ID once. Every score must be a finite numeric value in the inclusive interval [0, 1]. "
        "Never use a 1-5 or 0-100 scale. The confidence score [CONF]"
    )
    return [
        dict(
            role="system",
            content="You are a helpful assistant whose job is to assign confidence scores to supplied claims.",
        ),
        dict(
            role="user",
            content=instruction
            + CONFIDENCE_DEFINITION
            + context
            + "\nThe fixed claims are:\n"
            + body,
        ),
    ]


def request_plan(rows, model):
    """每人物一组置信度请求和四组支持请求。辅助文本直接来自缓存，采样预算为五回答。"""
    requests = []
    for name, row in rows.items():
        messages = [confidence_messages(row)]
        claims = "\n".join(
            str(i) + ": " + c["text"] for i, c in enumerate(row["claims"])
        )
        for auxiliary in row["auxiliary"]:
            messages.append(
                [
                    dict(
                        role="user",
                        content=SUPPORT_INSTRUCTION
                        + claims
                        + "\n\nThe text is:\n"
                        + auxiliary,
                    )
                ]
            )
        for i, message in enumerate(messages):
            requests.append(
                dict(
                    entity=name,
                    purpose="confidence" if i == 0 else f"support_{i}",
                    payload=dict(
                        model=model, messages=message, temperature=0, max_tokens=1000
                    ),
                )
            )
    return requests


def parse_scores(content, count, field):
    """按声明 ID 排序 JSONL 回复，拒绝漏项，避免将模型回复次序当作声明次序。"""
    text = content.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    items = (
        json.loads(text)
        if text.startswith("[")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    values = {item["id"]: item[field] for item in items}
    if len(items) != count or set(values) != set(range(count)):
        raise ValueError("The reply must provide each supplied claim ID exactly once")
    scores = [values[i] for i in range(count)]
    if any(
        not isinstance(v, (int, float))
        or isinstance(v, bool)
        or not math.isfinite(v)
        or (v not in (-1, 0, 1) if field == "score" else not 0 <= v <= 1)
        for v in scores
    ):
        raise ValueError("Invalid confidence or support score")
    return scores


class ChatCache:
    """使用学校兼容接口并保存可续跑的请求。密钥仅从 AIGC_API_KEY 读取，不写日志。"""

    def __init__(self, endpoint, folder, direct=False):
        """direct=True 使用校园网直连，绕过计算节点的通用 HTTP 代理。"""
        self.endpoint = endpoint
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if direct
            else urllib.request.build_opener()
        )
        self.records = []

    def complete(self, payload):
        """相同请求复用缓存。记录 token 与 HTTP 时间，供论文资源分析使用。"""
        key = hashlib.sha256(
            json.dumps(
                [self.endpoint, payload], sort_keys=True, ensure_ascii=False
            ).encode()
        ).hexdigest()
        path = self.folder / (key + ".json")
        cached = path.exists()
        if cached:
            record = read(path)
        else:
            request = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": "Bearer " + os.environ["AIGC_API_KEY"],
                    "Content-Type": "application/json",
                },
            )
            started = time.perf_counter()
            with self.opener.open(request, timeout=120) as response:
                result = json.load(response)
            record = dict(
                payload=payload,
                content=result["choices"][0]["message"]["content"],
                finish_reason=result["choices"][0].get("finish_reason"),
                usage=result.get("usage"),
                seconds=time.perf_counter() - started,
            )
            save(path, record)
        self.records.append(
            dict(
                request=key,
                cache_hit=cached,
                usage=record.get("usage"),
                seconds=record.get("seconds"),
            )
        )
        if record.get("finish_reason") in ("length", "content_filter"):
            raise ValueError("The scoring reply was truncated or filtered")
        return record["content"]


def score_claims(rows, plan, client):
    """组合五次请求的结果。输出 confidence 与四个支持票，直接供 claim_scoring.compute 使用。"""
    out = {}
    for request in plan:
        name, purpose = request["entity"], request["purpose"]
        field = "gpt-score" if purpose == "confidence" else "score"
        values = parse_scores(
            client.complete(request["payload"]), len(rows[name]["claims"]), field
        )
        if purpose == "confidence":
            out[name] = [dict(confidence=value, support=[]) for value in values]
        else:
            for claim, value in zip(out[name], values):
                claim["support"].append(value)
    return out
