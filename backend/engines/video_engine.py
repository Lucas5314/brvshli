"""Motor de vídeo: validación, metadatos y extracción de fotogramas por lotes con FFmpeg."""
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional
import cv2

from backend.utils.frame_utils import frame_filename, list_frame_files
from backend.utils.video_utils import is_ffmpeg_available, probe_video


class VideoEngine:
    """Gestiona extracción de fotogramas sin cargar el vídeo completo en RAM."""

    def get_metadata(self, video_path: Path) -> dict[str, Any]:
        return probe_video(video_path)

    def extract_frames(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        image_format: str = "png",
        max_frames: Optional[int] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        meta = self.get_metadata(video_path)
        total_expected = max_frames or meta.get("frame_count") or 0

        if is_ffmpeg_available():
            if progress_cb:
                progress_cb(5.0, "Extrayendo fotogramas con FFmpeg...")
            pattern = str(output_dir / f"frame_%06d.{image_format}")
            cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vsync", "0"]
            if max_frames:
                cmd.extend(["-frames:v", str(max_frames)])
            cmd.append(pattern)

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg falló al extraer fotogramas: {proc.stderr[-500:]}")
            extracted = len(list_frame_files(output_dir))
            if progress_cb:
                progress_cb(100.0, f"{extracted} fotogramas extraídos con FFmpeg.")
            return {"extracted_frames": extracted, "method": "ffmpeg", "output_dir": str(output_dir)}

        # Respaldo secuencial por stream con OpenCV (sin cargar todo en RAM)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el vídeo: {video_path}")

        idx = 1
        try:
            while True:
                if max_frames and idx > max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                out_path = output_dir / frame_filename(idx, image_format)
                cv2.imwrite(str(out_path), frame)
                if progress_cb and total_expected > 0 and idx % 10 == 0:
                    pct = min(99.0, (idx / total_expected) * 100.0)
                    progress_cb(pct, f"Extrayendo fotograma {idx}/{total_expected}...")
                idx += 1
        finally:
            cap.release()

        extracted = idx - 1
        if progress_cb:
            progress_cb(100.0, f"{extracted} fotogramas extraídos con OpenCV.")
        return {"extracted_frames": extracted, "method": "opencv", "output_dir": str(output_dir)}
