"""Motor de exportación: fotogramas RGBA y reconstrucción de vídeo con transparencia."""
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from backend.utils.frame_utils import list_frame_files, read_frame, save_rgba_frame
from backend.utils.mask_utils import combine_masks, feather_mask, load_mask
from backend.utils.video_utils import get_ffmpeg_path, probe_video


class ExportEngine:
    """Exporta secuencias PNG transparentes y vídeos VP9/ProRes conservando FPS y audio."""

    def export_rgba_sequence(
        self,
        frames_dir: Path,
        masks_base_dir: Path,
        object_ids: list[str],
        output_dir: Path,
        *,
        feather_radius: int = 0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict[str, Any]:
        frame_files = list_frame_files(frames_dir)
        if not frame_files:
            raise ValueError("No hay fotogramas extraídos para exportar.")

        output_dir.mkdir(parents=True, exist_ok=True)
        total = len(frame_files)
        exported_count = 0

        for idx, frame_path in enumerate(frame_files, start=1):
            bgr = read_frame(frame_path)
            h, w = bgr.shape[:2]

            frame_masks = []
            for obj_id in object_ids:
                mask_path = masks_base_dir / obj_id / f"frame_{idx:06d}.png"
                if mask_path.exists():
                    frame_masks.append(load_mask(mask_path))

            alpha = combine_masks(frame_masks, (h, w))
            if feather_radius > 0:
                alpha = feather_mask(alpha, feather_radius)

            out_path = output_dir / f"frame_{idx:06d}.png"
            save_rgba_frame(out_path, bgr, alpha)
            exported_count += 1

            if progress_cb and (idx % 5 == 0 or idx == total):
                pct = (idx / total) * 85.0
                progress_cb(pct, f"Exportando fotograma RGBA {idx}/{total}...")

        return {"exported_frames": exported_count, "rgba_dir": str(output_dir)}

    def rebuild_video_with_alpha(
        self,
        rgba_dir: Path,
        output_video_path: Path,
        *,
        fps: float,
        source_video_path: Optional[Path] = None,
        export_format: str = "webm_vp9",
        preserve_audio: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Path:
        ffmpeg_bin = get_ffmpeg_path()
        if not ffmpeg_bin:
            raise RuntimeError(
                "FFmpeg no está instalado en el PATH. Se exportaron los fotogramas RGBA, "
                "pero se requiere FFmpeg para reconstruir el vídeo."
            )

        if progress_cb:
            progress_cb(90.0, f"Reconstruyendo vídeo ({export_format}) con FFmpeg...")

        input_pattern = str(rgba_dir / "frame_%06d.png")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            f"{fps:.4f}",
            "-i",
            input_pattern,
        ]

        attach_audio = False
        if preserve_audio and source_video_path and source_video_path.exists():
            # Acepta tanto audio separado (.m4a/.wav/.aac) como vídeo original con pista de audio
            if source_video_path.suffix.lower() in (".m4a", ".aac", ".wav", ".opus", ".mp3", ".flac"):
                attach_audio = True
            else:
                try:
                    attach_audio = bool(probe_video(source_video_path).get("has_audio"))
                except Exception:
                    attach_audio = False

        if attach_audio and source_video_path is not None:
            cmd.extend(["-i", str(source_video_path), "-map", "0:v:0", "-map", "1:a?"])

        if export_format == "webm_vp9":
            cmd.extend([
                "-c:v", "libvpx-vp9",
                "-pix_fmt", "yuva420p",
                "-auto-alt-ref", "0",
                "-b:v", "0",
                "-crf", "28",
            ])
            if attach_audio:
                cmd.extend(["-c:a", "libopus", "-shortest"])
        elif export_format == "mov_prores":
            cmd.extend([
                "-c:v", "prores_ks",
                "-profile:v", "4444",
                "-pix_fmt", "yuva444p10le",
            ])
            if attach_audio:
                cmd.extend(["-c:a", "aac", "-shortest"])
        else:
            raise ValueError(f"Formato de vídeo no soportado: {export_format}")

        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        cmd.append(str(output_video_path))

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Error de FFmpeg al reconstruir vídeo: {proc.stderr[-600:]}")

        return output_video_path
