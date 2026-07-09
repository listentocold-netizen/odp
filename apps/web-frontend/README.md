# ODPlatform Web Frontend

第一阶段前端是无构建工具的静态页面，由 `apps/web-backend` 直接服务。

页面入口：

```text
GET /infer
```

文件说明：

- `infer.html`：上传和结果展示页面。
- `styles.css`：页面样式。
- `app.js`：调用 `POST /api/infer/image` 并渲染结果。
