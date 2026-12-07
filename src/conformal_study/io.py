"""Portable I/O; all dataset access is anchored to the selected repository root."""

import csv
import gzip
import json
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    """Read plain or gzip-compressed JSON without executing payloads.

    按文件后缀自动选择解压；数据结构保持不变。NPZ由调用方显式以
    allow_pickle=False读取，避免依赖旧pickle缓存。
    """
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    """Write a human-readable JSON artifact, rejecting NaN/infinity.

    自动创建父目录，保留中文字符，数值不可序列化时抛错。
    用于新运行产物；调用方必须指定outputs而非覆盖冻结输入。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def csv_read(path):
    """Load a CSV table while accepting a historical UTF-8 BOM.

    返回每行字典，值先保留为字符串；后续验证/绘图显式转换数值。
    这是I/O工具，不会自动选择最佳结果或修改实验分母。
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows):
    """Write result rows with stable first-seen column ordering.

    自动创建输出目录；空表抛异常，避免把失败实验伪装成一个成功空文件。
    各字段值由计算模块提供，本函数只负责序列化。
    """
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty result table")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def environment():
    """Record the cached pipeline's actual software environment.

    记录Python、NumPy、NetworkX及系统类型；此函数服务默认缓存路径，
    因此新模型前向与API调用计数为0。可选推理脚本单独记录实际模型运行。
    """
    import numpy
    import networkx

    return dict(
        python=platform.python_version(),
        numpy=numpy.__version__,
        networkx=networkx.__version__,
        platform=platform.system(),
        new_LLM_API_calls=0,
        new_model_forward_passes=0,
    )
