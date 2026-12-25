"""Motor dedicado de extracción de fotogramas, timestamps y audio separado."""
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from backend.utils.frame_utils import list_frame_files
from backend.utils.video_utils import (
    get_ffmpeg_path,
    get_ffprobe_path,
    is_ffmpeg_available,
    is_ffprobe_available,
    probe_video,
)


@dataclass
class FrameRecord:
    frame_id: str
    index: int
    filename: str
    timestamp_sec: float
    width: int
    height: int


class FrameExtractionEngine:
    """Extrae fotogramas en orden, conserva audio original y genera manifiesto reanudable."""

    def prepare_workspace(self, processing_root: Path, video_key: str) -> dict[str, Path]:
        base = processing_root / video_key
        dirs = {
            "base": base,
            "original": base / "original",
            "audio": base / "audio",
            "frames": base / "frames",
            "masks": base / "masks",
            "depth": base / "depth",
            "matting": base / "matting",
            "output": base / "output",
        }
        for path in dirs.values():
            path.mkdir(parents=True, exist_ok=True)
        return dirs

    def extract_audio(self, video_path: Path, audio_dir: Path) -> Optional[Path]:
        audio_dir.mkdir(parents=True, exist_ok=True)
        meta = probe_video(video_path)
        ffmpeg_bin = get_ffmpeg_path()
        if not meta.get("has_audio") or not ffmpeg_bin:
            return None

        audio_out = audio_dir / "original_audio.m4a"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(audio_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and audio_out.exists():
            return audio_out
        return None

    def _probe_timestamps(self, video_path: Path) -> list[float]:
        ffprobe_bin = get_ffprobe_path()
        if not ffprobe_bin:
            return []
        cmd = [
            ffprobe_bin,
            "-v",
            "quiet",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_pts_time,best_effort_timestamp_time",
            "-of",
            "json",
            str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return []
        try:
            payload = json.loads(proc.stdout)
            timestamps: list[float] = []
            for frame in payload.get("frames", []):
                raw = frame.get("best_effort_timestamp_time") or frame.get("pkt_pts_time")
                if raw is not None:
                    timestamps.append(float(raw))
            return timestamps
        except Exception:
            return []

    def extract_all(
        self,
        video_path: Path,
        processing_root: Path,
        video_key: str,
        *,
        batch_size: int = 32,
        image_format: str = "png",
        resume: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        dirs = self.prepare_workspace(processing_root, video_key)
        manifest_path = dirs["base"] / "manifest.json"
        meta = probe_video(video_path)
        fps = float(meta.get("fps") or 25.0)

        existing_frames = list_frame_files(dirs["frames"])
        if resume and manifest_path.exists() and existing_frames:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("completed") and len(existing_frames) == manifest.get("frame_count"):
                if progress_cb:
                    progress_cb(100.0, "Extracción reanudada desde caché (manifest.json).")
                return manifest

        ffmpeg_bin = get_ffmpeg_path()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg es obligatorio para FrameExtractionEngine.")

        if progress_cb:
            progress_cb(10.0, "Extrayendo audio original...")
        audio_path = self.extract_audio(video_path, dirs["audio"])

        if progress_cb:
            progress_cb(25.0, "Extrayendo fotogramas con FFmpeg...")
        pattern = str(dirs["frames"] / f"frame_%06d.{image_format}")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-fps_mode",
            "passthrough",
            "-threads",
            "0",
            pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Error de FFmpeg en extracción: {proc.stderr[-500:]}")

        frame_files = list_frame_files(dirs["frames"])
        timestamps = self._probe_timestamps(video_path)
        width = int(meta.get("width") or 0)
        height = int(meta.get("height") or 0)

        records: list[FrameRecord] = []
        total = len(frame_files)
        for start in range(0, total, max(1, batch_size)):
            batch = frame_files[start : start + max(1, batch_size)]
            for offset, fpath in enumerate(batch):
                idx = start + offset + 1
                ts = timestamps[idx - 1] if (idx - 1) < len(timestamps) else round((idx - 1) / max(fps, 1e-6), 6)
                records.append(
                    FrameRecord(
                        frame_id=f"{video_key}_f{idx:06d}",
                        index=idx,
                        filename=fpath.name,
                        timestamp_sec=ts,
                        width=width,
                        height=height,
                    )
                )
            if progress_cb:
                pct = 30.0 + ((start + len(batch)) / max(total, 1)) * 68.0
                progress_cb(pct, f"Indexando lote de fotogramas ({min(start + len(batch), total)}/{total})...")

        manifest = {
            "video_key": video_key,
            "source_video": str(video_path),
            "audio_path": str(audio_path) if audio_path else None,
            "fps": fps,
            "width": width,
            "height": height,
            "duration_seconds": float(meta.get("duration_seconds") or (total / max(fps, 1e-6))),
            "frame_count": total,
            "completed": True,
            "frames": [asdict(r) for r in records],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if progress_cb:
            progress_cb(100.0, f"Extracción completada: {total} fotogramas.")
        return manifest
