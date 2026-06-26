"""
HuggingFace 下载器 — 轻量 Web 服务
- 输入 repo id（模型/数据集），后台用 hf 下载到 NAS
- 默认走 hf-mirror.com 镜像，可按任务切回官方源
- 功能：HF 在线搜索 / 已下载库浏览 / LeRobot 识别 / 磁盘空间 / 下载用时与 ETA
- /api/widget 给 Homepage customapi 提供进度摘要
"""
import os
import json
import time
import fnmatch
import shutil
import threading
import subprocess
from pathlib import Path
from datetime import datetime
from queue import Queue, Empty
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from huggingface_hub import HfApi

# ---------------------------------------------------------------- config
DOWNLOAD_ROOT = Path(os.environ.get("DOWNLOAD_ROOT", "/data/downloads"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data/state"))
MIRROR_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
OFFICIAL_ENDPOINT = "https://huggingface.co"
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "1"))
# 单个任务网络失败时自动重试次数（hf 断点续传，重试只补未完成文件）
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
# 宿主机真实根路径（界面显示/复制用；容器内是 DOWNLOAD_ROOT=/data/downloads）
HOST_ROOT = os.environ.get("HOST_DOWNLOAD_ROOT", str(DOWNLOAD_ROOT))
# Homepage 上 lerobot 可视化容器地址（用于“在可视化里打开”）
LEROBOT_VIZ_URL = os.environ.get("LEROBOT_VIZ_URL", "http://192.168.1.123:7861/")
JOBS_FILE = DATA_DIR / "jobs.json"

DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- state
jobs = {}
jobs_lock = threading.Lock()
work_queue: "Queue[str]" = Queue()
_counter = 0
_counter_lock = threading.Lock()
_size_cache = {}   # path -> (mtime, size)


def now_iso():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def human_size(n):
    n = float(n or 0)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or unit == "TB":
            return f"{int(n)} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_speed(bps):
    return human_size(bps) + "/s"


def human_duration(s):
    s = int(s or 0)
    if s <= 0:
        return "-"
    if s < 60:
        return f"{s}秒"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}分{sec}秒"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}时{m}分"
    d, h = divmod(h, 24)
    return f"{d}天{h}时"


def dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def dir_size_cached(path: Path) -> int:
    try:
        mt = path.stat().st_mtime
    except OSError:
        return 0
    key = str(path)
    c = _size_cache.get(key)
    if c and c[0] == mt:
        return c[1]
    sz = dir_size(path)
    _size_cache[key] = (mt, sz)
    return sz


def save_jobs():
    try:
        with jobs_lock:
            data = list(jobs.values())
        tmp = JOBS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        tmp.replace(JOBS_FILE)
    except Exception:
        pass


def load_jobs():
    global _counter
    if not JOBS_FILE.exists():
        return
    try:
        data = json.loads(JOBS_FILE.read_text())
    except Exception:
        return
    maxid = 0
    for j in data:
        if j.get("status") in ("queued", "resolving", "downloading"):
            j["status"] = "interrupted"
            j["message"] = "服务重启，任务中断"
        jobs[j["id"]] = j
        try:
            maxid = max(maxid, int(j["id"].split("-")[-1]))
        except Exception:
            pass
    _counter = maxid


def new_job_id():
    global _counter
    with _counter_lock:
        _counter += 1
        return f"job-{_counter:04d}"


def is_lerobot(path: Path) -> bool:
    try:
        return (path / "meta").is_dir() and ((path / "data").exists() or (path / "videos").exists())
    except Exception:
        return False


# ---------------------------------------------------------------- worker
def resolve_total_size(api: HfApi, repo_id, repo_type, revision, includes):
    try:
        info = api.repo_info(
            repo_id=repo_id, repo_type=repo_type, revision=revision,
            files_metadata=True, timeout=30,
        )
    except Exception:
        return 0, 0
    total = 0
    count = 0
    for sib in (info.siblings or []):
        name = sib.rfilename
        size = getattr(sib, "size", None) or 0
        if includes and not any(fnmatch.fnmatch(name, pat) for pat in includes):
            continue
        total += size
        count += 1
    return total, count


def _download_attempt(job, cmd, env, target, log_path):
    """跑一次 hf download 子进程并监控进度。返回 returncode(int) 或 'canceled'。"""
    total = job.get("total_bytes", 0)
    try:
        logf = open(log_path, "ab")
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    except Exception as e:
        try:
            log_path.write_text(f"无法启动下载进程: {e}\n")
        except Exception:
            pass
        return 1
    job["pid"] = proc.pid
    last_bytes = dir_size(target)
    last_t = time.time()
    while True:
        ret = proc.poll()
        if job.get("cancel"):
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            job["status"] = "canceled"
            job["finished_at"] = now_iso()
            job["end_ts"] = time.time()
            job["speed"] = 0
            save_jobs()
            try:
                logf.close()
            except Exception:
                pass
            return "canceled"
        if ret is not None:
            break
        cur = dir_size(target)
        t = time.time()
        dt = max(t - last_t, 0.001)
        speed = max((cur - last_bytes) / dt, 0)
        job["downloaded_bytes"] = cur
        job["speed"] = speed
        if total > 0:
            job["percent"] = min(round(cur / total * 100, 1), 100.0)
            job["eta_seconds"] = int((total - cur) / speed) if speed > 1 else 0
        last_bytes = cur
        last_t = t
        save_jobs()
        time.sleep(1.5)
    try:
        logf.close()
    except Exception:
        pass
    return proc.returncode


def run_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return
    if job.get("cancel"):
        job["status"] = "canceled"
        job["finished_at"] = now_iso()
        save_jobs()
        return

    repo_id = job["repo_id"]
    repo_type = job["repo_type"]
    revision = job.get("revision") or None
    includes = job.get("includes") or []
    endpoint = MIRROR_ENDPOINT if job.get("mirror", True) else OFFICIAL_ENDPOINT
    target = DOWNLOAD_ROOT / (repo_type + "s") / repo_id
    target.mkdir(parents=True, exist_ok=True)
    job["local_path"] = str(target)
    job["endpoint"] = endpoint

    job["status"] = "resolving"
    job["started_at"] = now_iso()
    job["start_ts"] = time.time()
    job["message"] = "正在解析仓库大小…"
    save_jobs()
    api = HfApi(endpoint=endpoint)
    total, count = resolve_total_size(api, repo_id, repo_type, revision, includes)
    job["total_bytes"] = total
    job["files_total"] = count
    job["message"] = ""

    cmd = ["hf", "download", repo_id, "--repo-type", repo_type, "--local-dir", str(target)]
    if revision:
        cmd += ["--revision", revision]
    for pat in includes:
        cmd += ["--include", pat]

    env = dict(os.environ)
    env["HF_ENDPOINT"] = endpoint
    env["HF_HUB_DISABLE_XET"] = "1"
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # 加大握手/读取超时，抗网络抖动
    env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

    log_path = DATA_DIR / f"{job_id}.log"
    job["status"] = "downloading"
    save_jobs()

    # 失败自动重试：hf 断点续传，重试只补未完成的文件
    rc = None
    for attempt in range(1, MAX_RETRIES + 1):
        if job.get("cancel"):
            break
        if attempt > 1:
            job["message"] = f"网络中断，自动重试 {attempt}/{MAX_RETRIES}…"
            save_jobs()
        rc = _download_attempt(job, cmd, env, target, log_path)
        if rc == "canceled":
            return
        if rc == 0:
            break
        if attempt < MAX_RETRIES:
            time.sleep(5)

    cur = dir_size(target)
    job["downloaded_bytes"] = cur
    job["speed"] = 0
    job["eta_seconds"] = 0
    job["end_ts"] = time.time()
    job["message"] = ""
    if rc == 0:
        job["status"] = "completed"
        job["percent"] = 100.0
        if job.get("total_bytes", 0) <= 0:
            job["total_bytes"] = cur
    else:
        job["status"] = "error"
        tail = ""
        try:
            tail = log_path.read_text(errors="ignore")[-800:]
        except Exception:
            pass
        job["error"] = f"下载失败（重试 {MAX_RETRIES} 次后仍失败, exit {rc}）。日志尾部:\n{tail}"
    job["finished_at"] = now_iso()
    save_jobs()


def worker_loop():
    while True:
        try:
            job_id = work_queue.get(timeout=1)
        except Empty:
            continue
        try:
            run_job(job_id)
        except Exception as e:
            with jobs_lock:
                job = jobs.get(job_id)
            if job:
                job["status"] = "error"
                job["error"] = f"内部错误: {e}"
                job["finished_at"] = now_iso()
                job["end_ts"] = time.time()
                save_jobs()
        finally:
            work_queue.task_done()


# ---------------------------------------------------------------- app
app = FastAPI(title="HuggingFace Downloader")
load_jobs()
for _ in range(max(MAX_WORKERS, 1)):
    threading.Thread(target=worker_loop, daemon=True).start()


class DownloadReq(BaseModel):
    repo_id: str
    repo_type: str = "model"
    revision: Optional[str] = None
    includes: Optional[List[str]] = None
    mirror: bool = True


def enrich(j):
    out = dict(j)
    out["total_h"] = human_size(j.get("total_bytes", 0))
    out["downloaded_h"] = human_size(j.get("downloaded_bytes", 0))
    out["speed_h"] = human_speed(j.get("speed", 0))
    out["eta_h"] = human_duration(j.get("eta_seconds", 0))
    # 用时：运行中=已用，结束=总耗时
    start = j.get("start_ts")
    if start:
        if j.get("status") == "downloading":
            out["elapsed_h"] = human_duration(time.time() - start)
        elif j.get("end_ts"):
            out["duration_h"] = human_duration(j["end_ts"] - start)
    return out


@app.post("/api/download")
def start_download(req: DownloadReq):
    repo_id = (req.repo_id or "").strip().strip("/")
    if not repo_id:
        raise HTTPException(400, "repo_id 不能为空")
    if req.repo_type not in ("model", "dataset"):
        raise HTTPException(400, "repo_type 必须是 model 或 dataset")
    includes = [p.strip() for p in (req.includes or []) if p and p.strip()]
    jid = new_job_id()
    job = {
        "id": jid, "repo_id": repo_id, "repo_type": req.repo_type,
        "revision": (req.revision or "").strip() or None, "includes": includes,
        "mirror": bool(req.mirror), "status": "queued",
        "total_bytes": 0, "downloaded_bytes": 0, "files_total": 0,
        "speed": 0, "percent": 0, "eta_seconds": 0, "error": "",
        "message": "排队中…", "local_path": "", "endpoint": "",
        "created_at": now_iso(), "started_at": "", "finished_at": "",
        "start_ts": None, "end_ts": None,
    }
    with jobs_lock:
        jobs[jid] = job
    save_jobs()
    work_queue.put(jid)
    return {"ok": True, "id": jid}


@app.get("/api/jobs")
def list_jobs():
    with jobs_lock:
        data = sorted(jobs.values(), key=lambda j: j["id"], reverse=True)
    return [enrich(j) for j in data]


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    if job["status"] in ("queued", "resolving", "downloading"):
        job["cancel"] = True
        save_jobs()
        return {"ok": True}
    return {"ok": False, "msg": "任务非进行中"}


@app.post("/api/jobs/{job_id}/delete")
def delete_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if job["status"] in ("queued", "resolving", "downloading"):
            raise HTTPException(400, "请先取消进行中的任务")
        jobs.pop(job_id, None)
    save_jobs()
    return {"ok": True}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if job["status"] not in ("error", "interrupted", "canceled"):
            raise HTTPException(400, "只有失败/中断/已取消的任务可重试")
        # 重置并重新入队，hf 会断点续传补完已下载的部分
        job["status"] = "queued"
        job["error"] = ""
        job["message"] = "重试排队中…"
        job["cancel"] = False
        job["speed"] = 0
        job["eta_seconds"] = 0
        job["finished_at"] = ""
        job["end_ts"] = None
        job["start_ts"] = None
    save_jobs()
    work_queue.put(job_id)
    return {"ok": True, "id": job_id}


@app.get("/api/disk")
def disk():
    try:
        st = os.statvfs(str(DOWNLOAD_ROOT))
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        used = total - free
        return {
            "total": total, "free": free, "used": used,
            "total_h": human_size(total), "free_h": human_size(free),
            "used_h": human_size(used),
            "percent": round(used / total * 100, 1) if total else 0,
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/library")
def library():
    items = []
    for repo_type in ("model", "dataset"):
        base = DOWNLOAD_ROOT / (repo_type + "s")
        if not base.exists():
            continue

        def repo_marker(p: Path):
            for m in (".cache", ".gitattributes", "config.json", "meta", "README.md"):
                if (p / m).exists():
                    return True
            return False

        for org in sorted(base.iterdir()):
            if not org.is_dir():
                continue
            repos = []
            if repo_marker(org):
                repos.append((org, org.name))
            else:
                for name in sorted(org.iterdir()):
                    if name.is_dir() and repo_marker(name):
                        repos.append((name, f"{org.name}/{name.name}"))
            for p, rid in repos:
                try:
                    mt = p.stat().st_mtime
                except OSError:
                    mt = 0
                size = dir_size_cached(p)
                items.append({
                    "repo_id": rid, "repo_type": repo_type,
                    "size": size, "size_h": human_size(size),
                    "path": str(p),  # 容器内路径，删除用
                    "host_path": str(p).replace(str(DOWNLOAD_ROOT), HOST_ROOT, 1),  # 宿主机路径，显示/复制用
                    "mtime": datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M") if mt else "-",
                    "lerobot": is_lerobot(p),
                })
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"items": items, "viz_url": LEROBOT_VIZ_URL}


class DeleteReq(BaseModel):
    path: str


@app.post("/api/library/delete")
def library_delete(req: DeleteReq):
    p = Path(req.path).resolve()
    root = DOWNLOAD_ROOT.resolve()
    if root not in p.parents:
        raise HTTPException(400, "非法路径")
    if not p.exists():
        raise HTTPException(404, "目录不存在")
    shutil.rmtree(p, ignore_errors=True)
    # 清理空的 org 父目录
    try:
        parent = p.parent
        if parent != root and not any(parent.iterdir()):
            parent.rmdir()
    except Exception:
        pass
    _size_cache.pop(str(p), None)
    return {"ok": True}


@app.get("/api/search")
def search(q: str = Query(""), type: str = Query("model")):
    q = (q or "").strip()
    if not q:
        return {"items": []}
    # 容器内只通镜像（官方源需宿主代理，容器访问不到），搜索也走镜像
    api = HfApi(endpoint=MIRROR_ENDPOINT)
    try:
        if type == "dataset":
            res = api.list_datasets(search=q, limit=25)
        else:
            res = api.list_models(search=q, limit=25)
        out = []
        for it in res:
            lm = getattr(it, "lastModified", None)
            out.append({
                "id": it.id,
                "downloads": getattr(it, "downloads", 0) or 0,
                "likes": getattr(it, "likes", 0) or 0,
                "updated": lm.strftime("%Y-%m-%d") if hasattr(lm, "strftime") else "",
            })
        return {"items": out}
    except Exception as e:
        return {"items": [], "error": str(e)}


@app.get("/api/widget")
def widget():
    with jobs_lock:
        vals = list(jobs.values())
    active = [j for j in vals if j["status"] in ("downloading", "resolving")]
    queued = [j for j in vals if j["status"] == "queued"]
    completed = [j for j in vals if j["status"] == "completed"]
    errored = [j for j in vals if j["status"] in ("error", "interrupted")]
    cur = active[0] if active else None
    total_speed = sum(j.get("speed", 0) for j in active)
    return {
        "active": len(active), "queued": len(queued),
        "completed": len(completed), "errored": len(errored),
        "current": cur["repo_id"] if cur else "-",
        "percent": cur.get("percent", 0) if cur else 0,
        "speed": human_speed(total_speed),
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HuggingFace 下载器</title>
<style>
  :root{
    --bg1:#0d1320; --bg2:#131a2b; --card:rgba(30,41,59,.55); --card2:rgba(30,41,59,.35);
    --line:#2b3a52; --fg:#e8eef7; --mut:#93a4bd; --acc:#ffb733; --accd:#f59e0b;
    --ok:#34d399; --err:#f87171; --blue:#60a5fa; --bluedeep:#3b82f6; --purple:#a78bfa;
  }
  *{box-sizing:border-box}
  body{margin:0;color:var(--fg);font-family:-apple-system,Segoe UI,Roboto,"Microsoft YaHei",sans-serif;
    background:
      radial-gradient(1200px 600px at 12% -8%, rgba(96,165,250,.16), transparent 60%),
      radial-gradient(1000px 700px at 100% 0%, rgba(167,139,250,.13), transparent 55%),
      linear-gradient(160deg, var(--bg1), var(--bg2));
    background-attachment:fixed; min-height:100vh;}
  .wrap{max-width:1040px;margin:0 auto;padding:26px 18px 70px}
  header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:20px}
  h1{font-size:21px;margin:0;display:flex;align-items:center;gap:10px}
  .badge{font-size:11px;font-weight:700;color:#1a1205;background:linear-gradient(135deg,var(--acc),var(--accd));padding:3px 9px;border-radius:20px}
  .disk{min-width:230px}
  .disk .lbl{display:flex;justify-content:space-between;font-size:11px;color:var(--mut);margin-bottom:4px}
  .disk .bar{height:7px;background:rgba(0,0,0,.35);border-radius:5px;overflow:hidden}
  .disk .bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--ok),var(--blue))}
  .card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px;margin-bottom:18px;
    backdrop-filter:blur(8px);box-shadow:0 8px 30px rgba(0,0,0,.25)}
  .card h2{font-size:13px;margin:0 0 12px;color:var(--mut);font-weight:600;letter-spacing:.03em;text-transform:uppercase;display:flex;gap:8px;align-items:center}
  label{display:block;font-size:12px;color:var(--mut);margin:10px 0 5px}
  input,select{width:100%;background:rgba(10,15,25,.65);border:1px solid var(--line);color:var(--fg);border-radius:9px;padding:10px 11px;font-size:14px;outline:none;transition:border .15s}
  input:focus,select:focus{border-color:var(--blue)}
  .row{display:flex;gap:13px;flex-wrap:wrap}
  .row>div{flex:1;min-width:160px}
  .chk{display:flex;align-items:center;gap:8px;margin-top:14px}
  .chk input{width:auto}
  button{cursor:pointer;border:none;border-radius:9px;padding:10px 17px;font-size:14px;font-weight:600;transition:filter .15s,transform .05s}
  button:active{transform:translateY(1px)}
  .btn-go{background:linear-gradient(135deg,var(--acc),var(--accd));color:#1a1205;margin-top:14px}
  .btn-go:hover{filter:brightness(1.08)}
  .btn-sm{padding:5px 11px;font-size:12px;background:rgba(255,255,255,.08);color:var(--fg)}
  .btn-sm:hover{background:rgba(255,255,255,.15)}
  .btn-sm.danger{background:rgba(248,113,113,.14);color:var(--err)}
  .btn-sm.go{background:rgba(96,165,250,.16);color:var(--blue)}
  .btn-sm.viz{background:rgba(167,139,250,.16);color:var(--purple)}
  table{width:100%;border-collapse:collapse;font-size:13px}
  th,td{text-align:left;padding:9px 6px;border-bottom:1px solid rgba(255,255,255,.06);vertical-align:middle}
  th{color:var(--mut);font-weight:500;font-size:11px;text-transform:uppercase}
  .repo{font-weight:600}
  .meta{color:var(--mut);font-size:11px}
  .bar2{height:7px;background:rgba(0,0,0,.4);border-radius:5px;overflow:hidden;margin-top:5px}
  .bar2>i{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--purple));transition:width .5s}
  .pill{font-size:11px;padding:2px 9px;border-radius:11px;font-weight:600;white-space:nowrap}
  .s-downloading{background:rgba(96,165,250,.16);color:var(--blue)}
  .s-resolving{background:rgba(255,183,51,.16);color:var(--acc)}
  .s-queued{background:rgba(255,255,255,.08);color:var(--mut)}
  .s-completed{background:rgba(52,211,153,.16);color:var(--ok)}
  .s-error,.s-interrupted{background:rgba(248,113,113,.14);color:var(--err)}
  .s-canceled{background:rgba(255,255,255,.07);color:var(--mut)}
  .lr{font-size:10px;padding:1px 7px;border-radius:10px;background:rgba(167,139,250,.16);color:var(--purple);font-weight:700;margin-left:6px}
  .hint{color:var(--mut);font-size:12px;margin-top:6px}
  code{background:rgba(0,0,0,.3);padding:1px 5px;border-radius:4px;font-size:12px}
  a{color:var(--blue);text-decoration:none}
  details{margin-top:4px}
  summary{cursor:pointer;color:var(--err);font-size:11px}
  pre{white-space:pre-wrap;font-size:11px;color:var(--mut);background:rgba(0,0,0,.4);padding:8px;border-radius:6px;max-height:160px;overflow:auto}
  .tabs{display:flex;gap:6px;margin-bottom:4px}
  .tab{padding:5px 13px;border-radius:9px;font-size:13px;cursor:pointer;background:rgba(255,255,255,.05);color:var(--mut)}
  .tab.on{background:rgba(96,165,250,.18);color:var(--blue);font-weight:600}
  .srow{display:flex;justify-content:space-between;align-items:center;padding:8px 10px;border-radius:9px;cursor:pointer}
  .srow:hover{background:rgba(96,165,250,.1)}
  .empty{color:var(--mut);font-size:13px;padding:14px 4px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>🤗 HuggingFace 下载器 <span class="badge">hf-mirror</span></h1>
    <div class="disk">
      <div class="lbl"><span>NAS 存储</span><span id="diskTxt">—</span></div>
      <div class="bar"><i id="diskBar" style="width:0%"></i></div>
    </div>
  </header>

  <!-- 搜索 -->
  <div class="card">
    <h2>🔍 在线搜索 HuggingFace</h2>
    <div class="row">
      <div style="flex:3"><input id="sq" placeholder="搜模型/数据集关键词，回车搜索（如 lerobot、qwen、aloha）" onkeydown="if(event.key==='Enter')doSearch()"></div>
      <div style="max-width:160px">
        <select id="stype"><option value="model">模型 model</option><option value="dataset">数据集 dataset</option></select>
      </div>
      <div style="max-width:90px"><button class="btn-go" style="margin:0;width:100%" onclick="doSearch()">搜索</button></div>
    </div>
    <div id="sres"></div>
  </div>

  <!-- 下载表单 -->
  <div class="card">
    <h2>⬇️ 新建下载</h2>
    <div class="row">
      <div style="flex:2"><label>仓库 ID（repo id）</label><input id="repo" placeholder="例如 Qwen/Qwen2.5-7B-Instruct"></div>
      <div><label>类型</label><select id="type"><option value="model">模型 model</option><option value="dataset">数据集 dataset</option></select></div>
    </div>
    <div class="row">
      <div><label>版本/分支 revision（可选）</label><input id="rev" placeholder="main / commit / tag"></div>
      <div><label>文件过滤 include（可选，逗号分隔）</label><input id="inc" placeholder="*.safetensors, *.json"></div>
    </div>
    <div class="chk"><input type="checkbox" id="mirror" checked><label for="mirror" style="margin:0">使用 hf-mirror 镜像加速（取消则走官方 huggingface.co）</label></div>
    <button class="btn-go" onclick="start()">开始下载</button>
    <div class="hint">落盘到 NAS <code id="dlroot">/volume1/FermiBot/huggingface/&lt;models|datasets&gt;/&lt;repo&gt;</code></div>
    <div id="msg" class="hint"></div>
  </div>

  <!-- 任务 -->
  <div class="card">
    <h2>📋 下载任务</h2>
    <table><thead><tr><th>仓库</th><th>状态</th><th>进度</th><th>大小 / 速度</th><th>用时 / 预计</th><th></th></tr></thead>
    <tbody id="jobs"></tbody></table>
  </div>

  <!-- 已下载库 -->
  <div class="card">
    <h2>📦 已下载库 <span style="flex:1"></span><button class="btn-sm" onclick="loadLib()">刷新</button></h2>
    <div class="tabs">
      <div class="tab on" id="tab-all" onclick="setTab('all')">全部</div>
      <div class="tab" id="tab-model" onclick="setTab('model')">模型</div>
      <div class="tab" id="tab-dataset" onclick="setTab('dataset')">数据集</div>
    </div>
    <table><thead><tr><th>仓库</th><th>类型</th><th>大小</th><th>下载时间</th><th></th></tr></thead>
    <tbody id="lib"></tbody></table>
  </div>
</div>

<script>
let VIZ='http://192.168.1.123:7861/';
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function fmtN(n){return n>=1000?(n/1000).toFixed(n>=10000?0:1)+'k':n}
// 剪贴板：HTTPS/localhost 走原生 API，普通 HTTP 降级到 execCommand
function copyText(text,btn){
  const ok=()=>{const o=btn.dataset.o||btn.textContent;btn.dataset.o=o;btn.textContent='已复制 ✓';setTimeout(()=>btn.textContent=o,1200)};
  const fb=()=>{const ta=document.createElement('textarea');ta.value=text;ta.style.position='fixed';ta.style.opacity='0';
    document.body.appendChild(ta);ta.focus();ta.select();
    let done=false;try{done=document.execCommand('copy')}catch(e){}
    document.body.removeChild(ta);done?ok():prompt('请手动复制路径：',text)};
  if(navigator.clipboard && window.isSecureContext){navigator.clipboard.writeText(text).then(ok).catch(fb)}else{fb()}
}

async function doSearch(){
  const q=document.getElementById('sq').value.trim();
  const t=document.getElementById('stype').value;
  const box=document.getElementById('sres');
  if(!q){box.innerHTML='';return}
  box.innerHTML='<div class="empty">搜索中…</div>';
  try{
    const d=await (await fetch('/api/search?type='+t+'&q='+encodeURIComponent(q))).json();
    if(d.error){box.innerHTML='<div class="empty">搜索失败：'+esc(d.error)+'</div>';return}
    if(!d.items.length){box.innerHTML='<div class="empty">无结果</div>';return}
    box.innerHTML=d.items.map(it=>`<div class="srow" onclick="pick('${esc(it.id)}','${t}')">
      <div><span class="repo">${esc(it.id)}</span> <span class="meta">⬇ ${fmtN(it.downloads)} · ♥ ${fmtN(it.likes)}${it.updated?' · '+it.updated:''}</span></div>
      <button class="btn-sm go">填入 ↓</button></div>`).join('');
  }catch(e){box.innerHTML='<div class="empty">请求失败：'+e+'</div>'}
}
function pick(id,t){
  document.getElementById('repo').value=id;
  document.getElementById('type').value=t;
  document.getElementById('repo').scrollIntoView({behavior:'smooth',block:'center'});
  document.getElementById('msg').textContent='已填入：'+id+'，点“开始下载”';
}

async function start(){
  const repo=document.getElementById('repo').value.trim();
  const msg=document.getElementById('msg');
  if(!repo){msg.textContent='请填写仓库 ID';return}
  const inc=document.getElementById('inc').value.split(',').map(s=>s.trim()).filter(Boolean);
  const body={repo_id:repo,repo_type:document.getElementById('type').value,
    revision:document.getElementById('rev').value.trim()||null,includes:inc,
    mirror:document.getElementById('mirror').checked};
  msg.textContent='提交中…';
  try{
    const r=await fetch('/api/download',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const d=await r.json();
    if(r.ok){msg.textContent='已加入队列：'+d.id;document.getElementById('repo').value='';refresh()}
    else{msg.textContent='错误：'+(d.detail||JSON.stringify(d))}
  }catch(e){msg.textContent='请求失败：'+e}
}
async function cancel(id){await fetch('/api/jobs/'+id+'/cancel',{method:'POST'});refresh()}
async function del(id){await fetch('/api/jobs/'+id+'/delete',{method:'POST'});refresh()}
async function retry(id){await fetch('/api/jobs/'+id+'/retry',{method:'POST'});refresh()}

const NAMES={downloading:'下载中',resolving:'解析中',queued:'排队',completed:'完成',error:'失败',canceled:'已取消',interrupted:'中断'};
async function refresh(){
  let data;try{data=await (await fetch('/api/jobs')).json()}catch(e){return}
  const tb=document.getElementById('jobs');
  if(!data.length){tb.innerHTML='<tr><td colspan="6" class="empty">暂无任务</td></tr>';return}
  tb.innerHTML=data.map(j=>{
    const pct=j.percent||0;
    const prog=(j.status==='downloading'||j.status==='resolving')
      ?`<div>${pct}% <span class="meta">${j.files_total?('· '+j.files_total+' 文件'):''}</span></div><div class="bar2"><i style="width:${pct}%"></i></div>`
      :(j.status==='completed'?'100%':(j.message||'-'));
    const sz=(j.total_bytes>0)?`${j.downloaded_h} / ${j.total_h}`:(j.downloaded_h||'-');
    const spd=(j.status==='downloading')?`<div class="meta">${j.speed_h}</div>`:'';
    let tm='-';
    if(j.status==='downloading') tm=`已用 ${j.elapsed_h||'-'}<div class="meta">剩 ${j.eta_h||'…'}</div>`;
    else if(j.duration_h) tm=`耗时 ${j.duration_h}`;
    const err=j.error?`<details><summary>错误详情</summary><pre>${esc(j.error)}</pre></details>`:'';
    let act;
    if(['queued','resolving','downloading'].includes(j.status))
      act=`<button class="btn-sm danger" onclick="cancel('${j.id}')">取消</button>`;
    else if(['error','interrupted','canceled'].includes(j.status))
      act=`<button class="btn-sm go" onclick="retry('${j.id}')">重试</button> <button class="btn-sm" onclick="del('${j.id}')">删除</button>`;
    else
      act=`<button class="btn-sm" onclick="del('${j.id}')">删除</button>`;
    return `<tr><td><div class="repo">${esc(j.repo_id)}</div><div class="meta">${j.repo_type} · ${j.mirror?'镜像':'官方'} · ${j.id}</div>${err}</td>
      <td><span class="pill s-${j.status}">${NAMES[j.status]||j.status}</span></td>
      <td>${prog}</td><td>${sz}${spd}</td><td>${tm}</td><td>${act}</td></tr>`;
  }).join('');
}

let LIB=[],TAB='all';
function setTab(t){TAB=t;['all','model','dataset'].forEach(x=>document.getElementById('tab-'+x).classList.toggle('on',x===t));renderLib()}
async function loadLib(){
  try{const d=await (await fetch('/api/library')).json();LIB=d.items||[];VIZ=d.viz_url||VIZ;renderLib()}catch(e){}
}
function renderLib(){
  const tb=document.getElementById('lib');
  const rows=LIB.filter(x=>TAB==='all'||x.repo_type===TAB);
  if(!rows.length){tb.innerHTML='<tr><td colspan="5" class="empty">暂无已下载内容</td></tr>';return}
  tb.innerHTML=rows.map(x=>{
    const lr=x.lerobot?'<span class="lr">LeRobot</span>':'';
    const viz=x.lerobot?`<button class="btn-sm viz" onclick="window.open('${VIZ}','_blank')">可视化</button>`:'';
    const hp=x.host_path||x.path;
    return `<tr><td><span class="repo">${esc(x.repo_id)}</span>${lr}<div class="meta">${esc(hp)}</div></td>
      <td><span class="meta">${x.repo_type==='model'?'模型':'数据集'}</span></td>
      <td>${x.size_h}</td><td><span class="meta">${x.mtime}</span></td>
      <td style="white-space:nowrap">${viz}
        <button class="btn-sm" onclick='copyText(${JSON.stringify(hp)},this)'>复制路径</button>
        <button class="btn-sm danger" onclick='delLib(${JSON.stringify(x.path)},${JSON.stringify(x.repo_id)})'>删除</button></td></tr>`;
  }).join('');
}
async function delLib(path,id){
  if(!confirm('确定删除本地文件？\n'+id+'\n'+path))return;
  await fetch('/api/library/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path})});
  loadLib();loadDisk();
}
async function loadDisk(){
  try{const d=await (await fetch('/api/disk')).json();
    if(d.error)return;
    document.getElementById('diskTxt').textContent=`剩 ${d.free_h} / ${d.total_h}（已用 ${d.percent}%）`;
    document.getElementById('diskBar').style.width=d.percent+'%';
  }catch(e){}
}
refresh();loadLib();loadDisk();
setInterval(refresh,2000);
setInterval(loadDisk,15000);
setInterval(()=>{if(LIB.some(x=>1))loadLib()},20000);
</script>
</body>
</html>
"""
