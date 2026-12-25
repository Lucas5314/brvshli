"""Gestión de almacenamiento en disco separado por vídeo y tipo de artefacto."""
import json
import shutil
from pathlib import Path
from typing import Any, Optional

from backend.core.config import settings


class StorageManager:
    """Separa uploads, frames, masks y exports por `video_id`."""

    def __init__(self) -> None:
        settings.ensure_directories()

    def video_upload_dir(self, video_id: str) -> Path:
        path = settings.uploads_dir / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def video_frames_dir(self, video_id: str) -> Path:
        path = settings.frames_dir / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def video_masks_dir(self, video_id: str) -> Path:
        path = settings.masks_dir / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def object_masks_dir(self, video_id: str, object_id: str) -> Path:
        path = self.video_masks_dir(video_id) / object_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def video_exports_dir(self, video_id: str) -> Path:
        path = settings.exports_dir / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def metadata_path(self, video_id: str) -> Path:
        return self.video_upload_dir(video_id) / "metadata.json"

    def save_metadata(self, video_id: str, data: dict[str, Any]) -> None:
        path = self.metadata_path(video_id)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_metadata(self, video_id: str) -> Optional[dict[str, Any]]:
        path = self.metadata_path(video_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_videos(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not settings.uploads_dir.exists():
            return results
        for item in sorted(settings.uploads_dir.iterdir()):
            if item.is_dir():
                meta = self.load_metadata(item.name)
                if meta:
                    results.append(meta)
        return results

    def selections_path(self, video_id: str) -> Path:
        return self.video_masks_dir(video_id) / "objects.json"

    def save_objects(self, video_id: str, objects: list[dict[str, Any]]) -> None:
        self.selections_path(video_id).write_text(
            json.dumps(objects, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def load_objects(self, video_id: str) -> list[dict[str, Any]]:
        path = self.selections_path(video_id)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def delete_video(self, video_id: str) -> None:
        for base in (
            settings.uploads_dir,
            settings.frames_dir,
            settings.masks_dir,
            settings.exports_dir,
        ):
            target = base / video_id
            if target.exists():
                shutil.rmtree(target)


storage_manager = StorageManager()
