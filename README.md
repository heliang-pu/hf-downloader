# 🤗 HF Downloader

NAS 上的 **HuggingFace 模型/数据集下载器**。FastAPI + `hf` CLI 后端，自带 Web UI、HF 在线搜索、已下载库管理、LeRobot 数据集识别，并为 [Homepage](https://gethomepage.dev/) 仪表盘提供下载进度 widget。

为在国内 NAS（群晖等）上**稳定拉取 HuggingFace 资源**而生：默认走 `hf-mirror.com` 镜像，断点续传 + 失败自动重试。

---

## ✨ 功能

- **模型 / 数据集下载** — 输入 repo id 后台下载到 NAS，支持指定 `revision`、文件过滤（`--include`，如 `*.safetensors`）
- **镜像加速** — 默认 `HF_ENDPOINT=https://hf-mirror.com`，每个任务可勾选切回官方 `huggingface.co`
- **HF 在线搜索** — 界面直接搜模型/数据集（带下载量/点赞），点一下自动填入 repo id
- **实时进度** — 进度条 / 速度 / 已用时 / 预计剩余（ETA），基于「仓库总大小 vs 本地已下字节」实时计算
- **失败自动重试 + 手动重试** — 网络抖动自动重试（`hf` 断点续传，只补未完成文件）；失败/中断/取消的任务也可手动点「重试」续传
- **已下载库管理** — 列出本地模型/数据集（大小 / 宿主机路径 / 时间），可复制路径、删除
- **LeRobot 识别** — 自动识别 LeRobot 格式数据集（`meta/` + `data|videos`），一键跳转可视化容器
- **磁盘空间** — 顶部实时显示下载盘剩余空间
- **Homepage widget** — `/api/widget` 输出摘要，供 Homepage `customapi` 显示「进行中 / 进度 / 速度 / 已完成」

## 🚀 快速开始

```bash
git clone https://github.com/heliang-pu/hf-downloader.git
cd hf-downloader

# 编辑 compose.yaml：把 YOUR_NAS_IP 和 /your/nas/path 改成你的实际值
# 如需下载 gated/私有仓库，再 cp .env.example .env 并填 HF_TOKEN

docker compose up -d --build
```

打开 `http://<NAS_IP>:8095/` 即可使用。

## ⚙️ 配置（环境变量）

在 `compose.yaml` 的 `environment:` 下调整：

| 变量 | 默认 | 说明 |
|---|---|---|
| `HF_ENDPOINT` | `https://hf-mirror.com` | 下载/搜索/解析用的 HF 端点 |
| `HF_HUB_DISABLE_XET` | `1` | 关闭 Xet，强制经典 HTTPS（镜像兼容性最佳） |
| `HF_HUB_DOWNLOAD_TIMEOUT` | `60` | 单次请求握手/读取超时（秒），抗网络抖动 |
| `HF_TOKEN` | 空 | gated/私有仓库访问令牌，从 `.env` 读取 |
| `MAX_WORKERS` | `1` | 并发下载任务数（顺序更稳，可调大） |
| `MAX_RETRIES` | `3` | 单任务网络失败自动重试次数 |
| `HOST_DOWNLOAD_ROOT` | `/data/downloads` | 宿主机真实下载路径（界面显示/复制用） |
| `LEROBOT_VIZ_URL` | `http://YOUR_NAS_IP:7861/` | LeRobot 可视化容器地址（库里「可视化」按钮跳转） |

**端口**：`8095:8000`　**卷**：下载根 → `/data/downloads`，HF 缓存 → `/data/cache`，任务历史 → `/data/state`

## 🖥️ 使用

1. **搜索**（可选）：在搜索框输关键词（如 `qwen`、`lerobot`）→ 点结果「填入」
2. **下载**：填 repo id、选模型/数据集、（可选）revision/文件过滤 → 「开始下载」
3. **进度**：任务表实时显示进度/速度/用时/ETA；失败可点「重试」续传
4. **已下载库**：浏览本地内容，复制宿主机路径或删除；LeRobot 数据集可一键可视化

下载落盘到 `<HOST_DOWNLOAD_ROOT>/<models|datasets>/<repo_id>`。

## 🔌 API

| 方法 / 路径 | 说明 |
|---|---|
| `GET /` | Web UI |
| `POST /api/download` | 新建下载任务 `{repo_id, repo_type, revision?, includes?, mirror?}` |
| `GET /api/jobs` | 任务列表（含进度/速度/用时/ETA） |
| `POST /api/jobs/{id}/cancel` | 取消进行中的任务 |
| `POST /api/jobs/{id}/retry` | 重试失败/中断/取消的任务（断点续传） |
| `POST /api/jobs/{id}/delete` | 删除任务记录 |
| `GET /api/library` | 已下载库 |
| `POST /api/library/delete` | 删除本地文件 `{path}` |
| `GET /api/search?q=&type=model\|dataset` | 搜索 HuggingFace |
| `GET /api/disk` | 下载盘磁盘空间 |
| `GET /api/widget` | Homepage 摘要 |
| `GET /api/health` | 健康检查 |

## 📊 Homepage 集成

在 Homepage 的 `services.yaml` 加一张卡片：

```yaml
- HuggingFace 下载器:
    icon: si-huggingface
    href: http://<NAS_IP>:8095/
    siteMonitor: http://<NAS_IP>:8095/api/health
    widget:
      type: customapi
      url: http://<NAS_IP>:8095/api/widget
      refreshInterval: 2000
      mappings:
        - { field: active,    label: 进行中 }
        - { field: percent,   label: 进度, suffix: "%" }
        - { field: speed,     label: 速度 }
        - { field: completed, label: 已完成 }
```

> Homepage 容器需能访问 `<NAS_IP>:8095`（用宿主机 IP，不要用 `localhost`）。

## 🧱 工作原理 / 注意事项

- **下载引擎**：后台调用 `hf download`（huggingface_hub 1.x）。进度通过轮询目标目录大小 ÷ 仓库总大小估算，不依赖 CLI 的进度输出，稳定可靠。
- **容器内只通镜像**：容器网络命名空间通常没有宿主机代理，**访问不到 `huggingface.co`**（会超时）。因此下载、搜索、解析大小**全部走 `hf-mirror.com`**。如需官方源，需给容器配代理。
- **gated/私有仓库**：除 `HF_TOKEN` 外，还需先在该仓库的 HF 网页点**同意许可协议**。
- **Xet 已禁用**：`HF_HUB_DISABLE_XET=1` 强制经典 HTTPS 下载，兼容 hf-mirror。

## 📁 项目结构

```text
hf-downloader/
├── app/main.py          # FastAPI 后端 + 内嵌 Web UI
├── Dockerfile           # python:3.11-slim + huggingface_hub/fastapi/uvicorn
├── compose.yaml         # 部署配置（改占位符后即用）
├── .env.example         # HF_TOKEN 模板
└── README.md
```

## 🛠️ 运维

```bash
docker compose logs -f          # 看日志
docker compose restart          # 重启
docker compose up -d --build    # 改代码后重建
docker compose down             # 停止
```

任务历史存 `./state/jobs.json`，HF 缓存在 `./cache`（均不入库）。
