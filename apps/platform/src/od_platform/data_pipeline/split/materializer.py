# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName :materializer.py
# @Time     :2026/7/1 10:32:32
# @Author   :雨霓同学
# @Project  :ODPlatform
# @Function :把 SplitManifest 的三组样本真正的落盘到train,val,test目录中

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from od_platform.data_pipeline.split.manifest import PairList, SplitManifest

logger = logging.getLogger(__name__)


@dataclass(frozen=True)  # 让数据类的实例成为不可变对象
class SplitOutputDirs:
    train_images: Path
    val_images: Path
    test_images: Path
    train_labels: Path
    val_labels: Path
    test_labels: Path

    @classmethod
    def for_dataset_root(cls, root: Path) -> "SplitOutputDirs":
        return cls(
            train_images=root / "train" / "images",
            val_images=root / "val" / "images",
            test_images=root / "test" / "images",
            train_labels=root / "train" / "labels",
            val_labels=root / "val" / "labels",
            test_labels=root / "test" / "labels",
        )

    def all_dirs(self):
        return (self.train_images, self.train_labels, self.test_images,
                self.test_labels, self.val_images, self.val_labels)


def _place(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _materialize_one(pairs: PairList, images_dir: Path, labels_dir: Path) -> int:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img, lbl in pairs:
        _place(img, images_dir / img.name)
        _place(lbl, labels_dir / lbl.name)
    return len(pairs)


def materialize(manifest: SplitManifest, dirs: SplitOutputDirs) -> Dict[str, int]:
    for d in dirs.all_dirs():
        if d.exists():
            shutil.rmtree(d)
    counts = {
            "train": _materialize_one(manifest.train, dirs.train_images, dirs.train_labels),
            "val": _materialize_one(manifest.val, dirs.val_images, dirs.val_labels),
            "test": _materialize_one(manifest.test, dirs.test_images, dirs.test_labels),
            }
    logger.info(f"materialized {counts}")
    return counts