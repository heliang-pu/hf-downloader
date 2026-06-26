# hf-downloader

NAS 上的 HuggingFace 下载器（FastAPI + `hf` CLI）。下载开源模型/数据集，自带 Web UI、HF 在线搜索、已下载库管理，并为 [Homepage](https://gethomepage.dev/) 提供进度 widget。

> 下方 `<NAS_IP>` 与下载目录请替换成你的实际值（见 `compose.yaml` 注释）。

- Web UI / API: `http://<NAS_IP>:8095/`
- 下载落盘: `<下载目录>/<models|datasets>/<repo_id>`
- 默认镜像: `hf-mirror.com`（界面可按任务切回官方源；容器内只通镜像，搜索/下载/解析全走镜像）
- 功能: HF 在线搜索 / 已下载库浏览（LeRobot 识别+可视化跳转）/ 磁盘空间 / 下载用时与 ETA
- 接口: `/api/widget`(Homepage) `/api/health` `/api/disk` `/api/library` `/api/search`
- gated/私有仓库: 在 `.env` 填 `HF_TOKEN=` 后 `docker compose up -d`

## 运维

```bash
cd hf-downloader
cp .env.example .env              # 如需下载 gated/私有仓库，填入 HF_TOKEN
docker compose up -d --build      # 构建并启动
docker compose logs -f            # 看日志
docker compose restart            # 重启
docker compose down               # 停止
```

任务历史存 `./state/jobs.json`，HF 缓存在 `./cache`。
