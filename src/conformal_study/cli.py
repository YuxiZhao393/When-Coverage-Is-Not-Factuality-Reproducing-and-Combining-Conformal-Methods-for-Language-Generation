"""CPU reproduction is explicit; it never silently downloads models or calls APIs."""

import argparse
from pathlib import Path
import time
from .io import ROOT, read, save, environment


def main():
    """Dispatch the documented standalone CPU reproduction commands.

    --root指定仓库输入位置；--output相对当前工作目录解析，是新运行产物位置。
    reproduce调用计算函数，保存本次分数、阈值、指标和运行信息。
    默认路径不下载模型、不发API请求；plot要求先完成all。环境/耗时写入run.json。
    可从这里向下追踪Methods→score→calibrate→metrics调用链。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Root of the cloned research repository"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser(
        "reproduce",
        help="Recompute scores, calibration and evaluation from raw cached signals",
    )
    rep.add_argument(
        "--experiment", choices=["all", "conu", "cf", "combination"], default="all"
    )
    rep.add_argument("--config", type=Path, default=Path("configs/paper.json"))
    rep.add_argument("--output", type=Path, default=Path("outputs/reproduction"))
    plot = sub.add_parser("plot", help="Plot this run's computed tables")
    plot.add_argument("--output", type=Path, default=Path("outputs/reproduction"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if args.command == "reproduce":
        from .experiments import conu, cf_official, combination

        config = read(args.config if args.config.is_absolute() else root / args.config)
        output.mkdir(parents=True, exist_ok=True)
        save(output / "config.json", config)
        selected = (
            ["conu", "cf", "combination"]
            if args.experiment == "all"
            else [args.experiment]
        )
        started = time.perf_counter()
        for name, fn in [
            ("conu", conu),
            ("cf", cf_official),
            ("combination", combination),
        ]:
            if name in selected:
                fn(root, output, config)
        save(
            output / "run.json",
            dict(
                environment=environment(),
                experiments=selected,
                wall_seconds=time.perf_counter() - started,
            ),
        )
        print("Saved recomputed results under", output)
    else:
        from .plotting import render

        render(output)
        print("Saved recomputed tables and three figures under", output)
