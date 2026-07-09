# TN5000 第一阶段 Web 推理闭环说明

## 1. 阶段目标

第一阶段的目标不是完成 TN5000 肿瘤检测模型训练，而是先完成应用工程师负责的最小可用 Web 推理闭环：

```text
浏览器上传图片 -> 后端接收图片 -> 调用平台推理服务 -> 生成结果图 -> 返回检测 JSON -> 页面展示结果
```

该阶段解决的是“应用层能不能调用模型并展示结果”的工程问题。当前使用的权重仍然是本地已有 `best.pt`，不代表已经具备 TN5000 肿瘤检测能力。后续只需要替换为 TN5000 训练好的权重，应用层链路可以继续复用。

## 2. 新增代码

### 2.1 Web 后端

新增目录：

```text
apps/web-backend/
```

主要文件：

```text
apps/web-backend/app/main.py
apps/web-backend/app/__init__.py
apps/web-backend/requirements.txt
apps/web-backend/README.md
```

`main.py` 是第一阶段 Web 服务入口，使用 FastAPI 实现。它的作用包括：

- 提供页面入口 `GET /infer`。
- 提供健康检查接口 `GET /api/health`。
- 提供图片上传推理接口 `POST /api/infer/image`。
- 保存用户上传的图片到 `runs/web_uploads/`。
- 自动选择可用模型，优先读取 `OD_MODEL` 环境变量，其次选择 `models/trained/*best.pt`，最后回退到 `models/pretrained/yolo11n.pt`。
- 调用平台已有的 `infer_yolo()` 推理入口。
- 返回结果图地址、检测框列表、推理耗时和统计信息。

新增接口：

```text
GET /infer
```

返回上传检测页面。

```text
GET /api/health
```

用于检查后端是否启动、模型是否可用、支持哪些图片格式。

```text
POST /api/infer/image
```

接收上传图片并执行推理。支持格式：

```text
.jpg .jpeg .png .bmp
```

返回内容包括：

```text
success
model
uploaded_image_url
annotated_image_url
detections
stats
elapsed_ms
output_dir
```

### 2.2 Web 前端

新增目录：

```text
apps/web-frontend/
```

主要文件：

```text
apps/web-frontend/infer.html
apps/web-frontend/styles.css
apps/web-frontend/app.js
apps/web-frontend/README.md
```

前端暂时不引入 React/Vue/Vite 等构建工具，而是使用静态 HTML、CSS、JavaScript，目的是降低第一阶段复杂度，先把应用闭环跑通。

`infer.html` 的作用：

- 提供 TN5000 超声图像检测页面结构。
- 提供图片上传入口。
- 提供原图预览区。
- 提供结果图展示区。
- 提供检测列表展示区。

`styles.css` 的作用：

- 定义页面布局和视觉样式。
- 让页面更接近医学图像检测工具，而不是通用脚本页面。
- 保证原图、结果图、检测列表在桌面和较小屏幕下都能正常展示。

`app.js` 的作用：

- 检查后端健康状态。
- 读取用户选择的图片并预览。
- 调用 `POST /api/infer/image` 上传图片。
- 根据接口返回结果更新页面。
- 展示检测类别、置信度、bbox 坐标和推理耗时。
- 处理无结果、推理失败、后端异常等状态。

## 3. 修改代码

### 3.1 推理事件补充 detections

修改文件：

```text
apps/platform/src/od_platform/inference/pipeline.py
```

原先推理流水线虽然可以生成标注后的图片，但 `FrameEvent` 中的 `detections` 字段没有被填充，实际值是 `None`。这会导致 Web 后端只能拿到结果图，拿不到结构化检测框数据。

本阶段新增 `_extract_detections()`，将 Ultralytics 的 `result.boxes` 转换成 Web 可直接返回的字典列表：

```text
class_id
class_name
confidence
bbox.x1
bbox.y1
bbox.x2
bbox.y2
```

这样前端可以展示检测列表，后续也可以继续用于报告、表格、下载 JSON、病例记录等功能。

### 3.2 推理服务允许无 infer.yaml 调用

修改文件：

```text
apps/platform/src/od_platform/inference/service.py
```

原先 `InferService` 默认读取 `infer.yaml`。当前仓库中没有完整的 `infer.yaml`，而 Web 后端每次上传图片都会通过运行时参数传入：

```text
source
model
experiment_name
save
show
```

因此本阶段调整为：

- 如果默认 `apps/platform/configs/runtime/infer.yaml` 存在，则继续读取。
- 如果不存在，则跳过 YAML，仅使用 Web 后端传入的运行时参数。

这个改动的目的，是让 Web 推理接口不被缺省配置文件阻塞，同时保持 CLI 和已有配置体系的兼容性。

### 3.3 注册 odp-infer 命令

修改文件：

```text
apps/platform/pyproject.toml
```

新增脚本入口：

```text
odp-infer = "od_platform.cli.model_infer:main"
```

项目中已经存在 `model_infer.py`，但之前没有注册命令入口。补上后，安装平台包后可以通过 `odp-infer` 运行推理命令，方便后续命令行验证和应用联调。

## 4. 运行方式

进入后端目录：

```powershell
cd C:\Users\kings\Desktop\ODPlatform\apps\web-backend
```

安装依赖：

```powershell
pip install -r requirements.txt
```

启动服务：

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

浏览器打开：

```text
http://127.0.0.1:8001/infer
```

如果需要指定 TN5000 模型，可以先设置环境变量：

```powershell
$env:OD_MODEL="C:\Users\kings\Desktop\ODPlatform\models\trained\tn5000-best.pt"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## 5. 当前阶段作用

第一阶段完成后，应用工程师侧已经具备以下能力：

- 可以在浏览器中上传图片。
- 可以通过后端调用平台推理服务。
- 可以生成并访问检测后的结果图。
- 可以返回结构化 detections JSON。
- 可以在页面展示检测类别、置信度、bbox 和耗时。
- 可以通过 `OD_MODEL` 环境变量切换不同权重。

这说明应用层链路已经打通。后续算法工程师提供 TN5000 肿瘤检测权重后，应用层不需要大改，只需要替换模型路径并确认类别名即可。

## 6. 当前边界

第一阶段仍有以下边界：

- 当前默认模型可能不是 TN5000 肿瘤检测模型，检测结果不具备医学意义。
- 当前页面是最小可用版本，还没有病例管理、结果下载、用户登录、历史记录等功能。
- 当前后端是单机本地服务，未做生产部署、安全鉴权、并发队列和大文件限制。
- 当前只支持单张图片上传，不支持批量上传。
- 当前结果图保存在本地 `runs/` 目录，未接入对象存储或数据库。

## 7. 后续建议

第二阶段建议围绕 TN5000 正式化继续推进：

- 使用 TN5000 训练好的 `best.pt` 替换当前模型。
- 明确 TN5000 类别名，并在页面中展示医学语义。
- 增加上传文件大小限制和错误提示优化。
- 增加结果 JSON 下载功能。
- 增加推理结果历史记录。
- 增加接口文档和演示截图。

