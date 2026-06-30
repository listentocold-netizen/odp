

from pathlib import Path
from typing import List, Tuple

#找到Workspace的根目录
WORKSPACE_MARKER: str = ".odp-workspace"

def _find_workspace_root(start: Path,
                         markers: Tuple[str, ...] = (WORKSPACE_MARKER,)) -> Path:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for parent in [current, *current.parents]:
        for marker in markers:
            if(parent / marker).exists():
                return parent
    raise FileNotFoundError(f"找不到workspace marker文件({markers})"
                            f"请确认仓库根目录已存在{WORKSPACE_MARKER}文件")


# 计算ROOT_DIR位置
ROOT_DIR: Path = _find_workspace_root(Path(__file__))

# 端的根目录APP_DIR
APP_DIR: Path = ROOT_DIR / "apps" / "platform"

# 共享资产
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
RUNS_DIR: Path = ROOT_DIR / "runs"

# 模型的子目录
PRETRAINED_MODELS_DIR: Path = MODELS_DIR / "pretrained"
TRAINED_MODELS_DIR: Path = MODELS_DIR / "trained"

# 数据集的子目录
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

# 端私有资产
CONFIGS_DIR: Path = APP_DIR / "configs"
LOGGING_DIR: Path = APP_DIR / "logging"
UNIT_TEST_DIR: Path = APP_DIR / "tests"

# 顶层的文档目录
DOCS_DIR: Path = ROOT_DIR / "docs"

# 工程基础目录共享的

SCRIPTS_DIR: Path = ROOT_DIR / "scripts"

# 对外暴露的要初始化的目录列表
def get_dirs_to_initialize() -> List[Path]:
    return [
        DATA_DIR,
        MODELS_DIR,
        RUNS_DIR,
        PRETRAINED_MODELS_DIR,
        TRAINED_MODELS_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CONFIGS_DIR,
        LOGGING_DIR,
        UNIT_TEST_DIR,
        DOCS_DIR,
        SCRIPTS_DIR
    ]


if __name__ == "__main__":
    print(f"ROOT_DIR: {ROOT_DIR}")
    print(f"APP_DIR: {APP_DIR}")
    print(f"DATA_DIR: {DATA_DIR}")
    print(f"MODELS_DIR: {MODELS_DIR}")
    print(f"RUNS_DIR: {RUNS_DIR}")
    print(f"PRETRAINED_MODELS_DIR: {PRETRAINED_MODELS_DIR}")
    print(f"TRAINED_MODELS_DIR: {TRAINED_MODELS_DIR}")
    print(f"RAW_DATA_DIR: {RAW_DATA_DIR}")
    print(f"PROCESSED_DATA_DIR: {PROCESSED_DATA_DIR}")
    print(f"CONFIGS_DIR: {CONFIGS_DIR}")
    print(f"LOGGING_DIR: {LOGGING_DIR}")
    print(f"UNIT_TEST_DIR: {UNIT_TEST_DIR}")
    print(f"DOCS_DIR: {DOCS_DIR}")
    print(f"SCRIPTS_DIR: {SCRIPTS_DIR}")
    for d in get_dirs_to_initialize():
        print(f"要初始化的目录: {d.relative_to(ROOT_DIR)}")