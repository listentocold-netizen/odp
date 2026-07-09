# ODPlatform Web Frontend

前端是无构建工具的静态页面，由 `apps/web-backend` 直接服务。

页面入口：

```text
GET /infer
```

文件说明：

- `infer.html`：上传和结果展示页面。
- `styles.css`：页面样式。
- `app.js`：调用 `GET /api/health` 显示 TN5000 模型/参数/类别信息，调用 `POST /api/infer/image` 并渲染结果。

第二阶段页面新增：

- 当前模型名称。
- `infer.yaml` 推荐推理参数。
- `infer_pipeline_TN.yaml` 标签映射后的类别信息。
- 医学免责声明。
- 无检测结果时显示“未检测到疑似区域”。
- 后端返回结构化错误时显示 `detail.message`。
- 类别契约异常时顶部状态显示“类别配置异常”。

文件夹检测能力：

- 页面提供“单张 / 文件夹”模式切换。
- 文件夹模式使用浏览器的目录选择能力上传多张图片。
- 批量结果区展示成功数、失败数、有检测结果的图片数。
- 点击某一张批量结果，可切换查看该图片的结果图和检测列表。
