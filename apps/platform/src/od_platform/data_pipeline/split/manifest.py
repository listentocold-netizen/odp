# @Function :将划分好的结果，组成一个结果载体（三组样本+ 可复现元数据）

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from typing import Dict, List, Tuple

# 先定义好一对样本（图片的路径 + 标注的路径）
Pair = Tuple[Path, Path]
PairList = List[Pair]


@dataclass
class SplitManifest:
    # 三组样本
    train: PairList = field(default_factory=list)
    val: PairList = field(default_factory=list)
    test: PairList = field(default_factory=list)

    # 可复现元数据
    train_rate: float | int = 0.8
    val_rate: float | int = 0.1
    test_rate: float | int = 0.1

    random_state: int = 1210
    strategy: str = "random"

    def summary(self) -> Dict[str, int]:
        return {
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
            "total": len(self.train) + len(self.val) + len(self.test)
        }