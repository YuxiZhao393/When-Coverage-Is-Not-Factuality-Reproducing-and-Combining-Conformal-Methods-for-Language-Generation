"""Score fixed Part 4 claims with CF / 4o-mini, or export the request plan."""

import argparse
from pathlib import Path

from prepare_data import write_cache

from conformal_study.cf_scoring import ChatCache, request_plan, score_claims
from conformal_study.io import read, save


def main():
    """读取工作副本，默认执行评分。--plan-only 仅输出提示词，不需要 API 密钥。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="Root produced by prepare_data.py"
    )
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument(
        "--endpoint", default="https://aigc-api.hkust-gz.edu.cn/api/v2/chat/completions"
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Use campus route without an environment proxy",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    base = args.output / "data/combination"
    rows = read(base / "responses.json.gz")
    plan = request_plan(rows, args.model)
    save(args.output / "cf_requests.json", plan)
    if args.plan_only:
        print("Prepared", len(plan), "logical requests")
        return
    client = ChatCache(args.endpoint, args.output / "cf_api_cache", args.direct)
    scored = score_claims(rows, plan, client)
    # 全部人物完成后再替换工作副本输入，避免将部分评分混入正式指标。
    write_cache(base / "cf_judgments.json.gz", scored)
    save(args.output / "cf_usage.json", dict(model=args.model, records=client.records))
    print("Saved CF judgments for", len(scored), "biographies")


if __name__ == "__main__":
    main()
