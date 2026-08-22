"""Веб-бэкенд AI Guitar Tab Transcriber.

Запуск из корня проекта:
    venv\\Scripts\\python.exe -m uvicorn web.server:app --reload

Пайплайн тот же, что в desktop-приложении (см. tab_engine.py), но задачи
обрабатываются в фоне последовательно (один воркер), а прогресс отдаётся
клиенту через поллинг.
"""
import os
import sys
import shutil
import threading
import time
import traceback
import uuid
from queue import Queue

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WEB_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import tab_engine  # noqa: E402

JOBS_DIR = os.path.join(WEB_DIR, "jobs")
STATIC_DIR = os.path.join(WEB_DIR, "static")
LOG_PATH = os.path.join(PROJECT_ROOT, "log.txt")

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a"}
JOB_TTL_SECONDS = 60 * 60  # чистим job-папки старше часа

os.makedirs(JOBS_DIR, exist_ok=True)

app = FastAPI(title="AI Guitar Tab Transcriber")

# --- Хранилище задач в памяти ------------------------------------------------
jobs = {}          # job_id -> dict(status, step, total_steps, message, tab_text, error, bpm, gp5_available)
job_grids = {}      # job_id -> grid (для отложенной генерации .gp5), не отдаётся клиенту напрямую
job_previews = {}   # job_id -> путь к синтезированному preview.wav (или None)
job_cancel_events = {}
jobs_lock = threading.Lock()
job_queue = Queue()


def log_error(context, exc):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n=== {context} ===\n")
        f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def cleanup_old_jobs():
    now = time.time()
    if not os.path.isdir(JOBS_DIR):
        return
    for name in os.listdir(JOBS_DIR):
        job_dir = os.path.join(JOBS_DIR, name)
        try:
            if os.path.isdir(job_dir) and now - os.path.getmtime(job_dir) > JOB_TTL_SECONDS:
                shutil.rmtree(job_dir, ignore_errors=True)
                with jobs_lock:
                    jobs.pop(name, None)
                    job_grids.pop(name, None)
                    job_previews.pop(name, None)
                    job_cancel_events.pop(name, None)
        except OSError:
            continue


def worker_loop():
    while True:
        job_id = job_queue.get()
        try:
            _process_job(job_id)
        except Exception as e:  # защита воркера от падения на неожиданной ошибке
            log_error(f"Воркер: необработанная ошибка для job {job_id}", e)
            with jobs_lock:
                jobs[job_id].update(status="error", error=f"Внутренняя ошибка: {e}")
        finally:
            job_queue.task_done()


def _process_job(job_id):
    with jobs_lock:
        job = jobs[job_id]
        job["status"] = "running"
        audio_path = job["audio_path"]
        work_dir = job["work_dir"]
    cancel_event = job_cancel_events[job_id]

    def progress_cb(step, total_steps, message):
        with jobs_lock:
            jobs[job_id].update(step=step, total_steps=total_steps, message=message)

    try:
        result = tab_engine.run_pipeline(
            audio_path, work_dir, progress_cb=progress_cb, cancel_event=cancel_event
        )
        with jobs_lock:
            jobs[job_id].update(
                status="done",
                message="Готово!",
                tab_text=result["tab_text"],
                bpm=result["bpm"],
                gp5_available=result["gp5_available"],
                preview_available=bool(result.get("preview_wav_path")),
            )
            job_grids[job_id] = result["grid"]
            job_previews[job_id] = result.get("preview_wav_path")
    except tab_engine.PipelineError as e:
        with jobs_lock:
            jobs[job_id].update(status="error", error=str(e))
    except Exception as e:
        log_error(f"Ошибка обработки job {job_id}", e)
        with jobs_lock:
            jobs[job_id].update(status="error", error=f"Непредвиденная ошибка: {e}")


_worker_thread = threading.Thread(target=worker_loop, daemon=True)
_worker_thread.start()


# --- API ---------------------------------------------------------------------
@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)):
    cleanup_old_jobs()

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Неподдерживаемый формат файла: {ext or '(нет расширения)'}")

    job_id = uuid.uuid4().hex
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    audio_path = os.path.join(job_dir, f"input{ext}")

    with open(audio_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    with jobs_lock:
        jobs[job_id] = {
            "status": "queued",
            "step": 0,
            "total_steps": 4,
            "message": "В очереди...",
            "tab_text": None,
            "error": None,
            "bpm": None,
            "gp5_available": False,
            "preview_available": False,
            "audio_path": audio_path,
            "work_dir": job_dir,
        }
        job_cancel_events[job_id] = threading.Event()

    job_queue.put(job_id)
    return {"job_id": job_id}


def _public_job_view(job):
    return {
        "status": job["status"],
        "step": job["step"],
        "total_steps": job["total_steps"],
        "message": job["message"],
        "tab_text": job["tab_text"],
        "error": job["error"],
        "bpm": job["bpm"],
        "gp5_available": job["gp5_available"],
        "preview_available": job["preview_available"],
    }


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Задача не найдена (возможно, устарела и была удалена).")
        return JSONResponse(_public_job_view(job))


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(404, "Задача не найдена.")
        event = job_cancel_events.get(job_id)
    if event is not None:
        event.set()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/download.txt")
async def download_txt(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["status"] != "done":
            raise HTTPException(404, "Табулатура ещё не готова.")
        tab_text = job["tab_text"]
        job_dir = job["work_dir"]

    out_path = os.path.join(job_dir, "tab.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tab_text)
    return FileResponse(out_path, filename="tab.txt", media_type="text/plain; charset=utf-8")


@app.get("/api/jobs/{job_id}/preview.wav")
async def preview_wav(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["status"] != "done":
            raise HTTPException(404, "Табулатура ещё не готова.")
        preview_path = job_previews.get(job_id)

    if not preview_path or not os.path.exists(preview_path):
        raise HTTPException(404, "Превью недоступно для этой задачи.")
    return FileResponse(preview_path, media_type="audio/wav")


@app.get("/api/jobs/{job_id}/download.gp5")
async def download_gp5(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["status"] != "done":
            raise HTTPException(404, "Табулатура ещё не готова.")
        if not job["gp5_available"]:
            raise HTTPException(501, "На сервере не установлен PyGuitarPro.")
        bpm = job["bpm"]
        job_dir = job["work_dir"]
        grid = job_grids.get(job_id)

    if grid is None:
        raise HTTPException(404, "Данные для экспорта недоступны.")

    out_path = os.path.join(job_dir, "tab.gp5")
    try:
        tab_engine.render_guitarpro(grid, bpm, out_path)
    except tab_engine.PipelineError as e:
        raise HTTPException(500, str(e))
    return FileResponse(out_path, filename="tab.gp5", media_type="application/octet-stream")


# --- Статика фронтенда --------------------------------------------------------
@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
