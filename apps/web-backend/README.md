# ODPlatform Web Backend

最小 TN5000 Web 推理后端，提供上传图片推理接口和 `/infer` 页面入口。

## 安装

```powershell
pip install -e ..\platform
pip install -r requirements.txt
```

## 启动

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

打开：

```text
http://127.0.0.1:8000/infer
```

## 模型选择

默认优先级：

1. `OD_MODEL` 环境变量指定的模型路径。
2. `models/trained/*best.pt` 中最新的模型。
3. `models/pretrained/yolo11n.pt`。

示例：

```powershell
$env:OD_MODEL="models\trained\tn5000-best.pt"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## 接口

`POST /api/infer/image`

- form-data 字段：`file`
- 支持：`jpg`、`jpeg`、`png`、`bmp`
- 返回：结果图 URL、检测列表、耗时、统计信息
