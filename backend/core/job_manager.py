"""Gestor ligero de trabajos en segundo plano con estado y progreso."""
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class JobInfo:
    job_id: str
    task_type: str
    video_id: str
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    message: str = "En cola"
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "task_type": self.task_type,
            "video_id": self.video_id,
            "status": self.status.value,
            "progress": round(self.progress, 2),
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobManager:
    """Ejecuta tareas pesadas (FFmpeg, lotes de máscaras) sin bloquear la API."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobInfo] = {}
        self._lock = threading.Lock()

    def create_job(self, task_type: str, video_id: str) -> JobInfo:
        job_id = str(uuid.uuid4())
        info = JobInfo(job_id=job_id, task_type=task_type, video_id=video_id)
        with self._lock:
            self._jobs[job_id] = info
        return info

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[JobStatus] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        result: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0.0, min(100.0, progress))
            if message is not None:
                job.message = message
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            job.updated_at = datetime.now(timezone.utc).isoformat()

    def get_job(self, job_id: str) -> Optional[JobInfo]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, video_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        if video_id:
            jobs = [j for j in jobs if j.video_id == video_id]
        return [j.to_dict() for j in sorted(jobs, key=lambda x: x.created_at, reverse=True)]

    def run_in_background(
        self,
        task_type: str,
        video_id: str,
        fn: Callable[..., dict[str, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> JobInfo:
        job = self.create_job(task_type=task_type, video_id=video_id)

        def _worker() -> None:
            self.update_job(job.job_id, status=JobStatus.RUNNING, progress=1.0, message="Iniciando...")
            try:
                def progress_cb(pct: float, msg: str) -> None:
                    self.update_job(job.job_id, progress=pct, message=msg)

                result = fn(progress_cb=progress_cb, *args, **kwargs)
                self.update_job(
                    job.job_id,
                    status=JobStatus.COMPLETED,
                    progress=100.0,
                    message="Completado",
                    result=result,
                )
            except Exception as exc:
                self.update_job(
                    job.job_id,
                    status=JobStatus.FAILED,
                    message="Error en el procesamiento",
                    error=str(exc),
                )

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return job


job_manager = JobManager()
