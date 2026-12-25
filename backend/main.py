"""Punto de entrada principal de la API FastAPI y servicio de frontend estático."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import export, frames, processing, selection, videos
from backend.core.config import settings
from backend.utils.video_utils import is_ffmpeg_available, is_ffprobe_available

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API modular para eliminación de fondos en vídeo con selección multi-objeto.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(videos.router)
app.include_router(frames.router)
app.include_router(selection.router)
app.include_router(processing.router)
app.include_router(export.router)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "ffmpeg": is_ffmpeg_available(),
        "ffprobe": is_ffprobe_available(),
    }


frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
