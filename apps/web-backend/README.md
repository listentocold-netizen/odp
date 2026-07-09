# ODPlatform Web Backend

TN5000 Web 推理后端，提供上传图片推理接口和 `/infer` 页面入口。

## 安装

```powershell
pip install -e ..\platform
pip install -r requirements.txt
```

## 启动

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

打开：

```text
http://127.0.0.1:8000/infer
```

## 模型选择

默认优先级：

1. `OD_MODEL` 环境变量指定的模型路径。
2. 仓库根目录的 `tn5000_yolo11n_baseline-20260708-170552-yolo11n.pt-best.pt`。
3. `models/trained/*tn5000*best*.pt` 中最新的 TN5000 模型。
4. `models/trained/*best.pt` 中最新的模型。
5. `models/pretrained/yolo11n.pt`。

第二阶段默认读取仓库根目录的交付文件：

- `TN5000.yaml`：类别和数据集元信息。
- `infer.yaml`：推荐 `conf`、`iou`、`imgsz`、`max_det` 等推理参数。
- `infer_pipeline_TN.yaml`：TN5000 标签映射和结果图绘制配置。
- `odp_audit.json`：推理结果字段约定参考。

示例：

```powershell
$env:OD_MODEL="C:\Users\kings\Desktop\ODPlatform\tn5000_yolo11n_baseline-20260708-170552-yolo11n.pt-best.pt"
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## 接口

`GET /api/health`

- 返回：模型、类别、推荐推理参数、类别契约检查结果。
- `class_contract.ok=true` 表示模型类别、`TN5000.yaml` 和 `infer_pipeline_TN.yaml` 映射一致。

`POST /api/infer/image`

- form-data 字段：`file`
- 支持：`jpg`、`jpeg`、`png`、`bmp`
- 返回：结果图 URL、检测列表、TN5000 类别信息、推理参数、耗时、统计信息。
- 无检测结果时返回 `has_detections=false` 和 `message=未检测到疑似区域`。

`POST /api/infer/folder`

- form-data 字段：`files`
- 支持一次上传多个 `jpg`、`jpeg`、`png`、`bmp`
- 单次最多 `200` 张
- 返回：批量汇总、每张图片的检测结果、每张图片的错误信息
- 每张图片复用单图推理流程，返回字段与 `POST /api/infer/image` 基本一致

## 错误码

| 场景 | HTTP 状态 | code |
|---|---:|---|
| 模型文件不存在 | 503 | `MODEL_NOT_FOUND` |
| 图片格式不支持 | 400 | `UNSUPPORTED_IMAGE_FORMAT` |
| 图片无法读取 | 400 | `IMAGE_UNREADABLE` |
| GPU/CPU 推理失败 | 500 | `INFER_DEVICE_FAILED` |
| 通用推理失败 | 500 | `INFER_FAILED` |
| 类别配置不一致 | 409 | `CLASS_CONTRACT_MISMATCH` |
| 模型加载失败 | 500 | `MODEL_LOAD_FAILED` |
| 文件夹为空 | 400 | `EMPTY_FOLDER` |
| 文件数量过多 | 400 | `TOO_MANY_FILES` |
