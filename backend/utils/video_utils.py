"""Utilidades para inspeccionar vídeos con ffprobe/OpenCV."""
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
import cv2

KNOWN_FFMPEG_PATHS = [
    Path(r"C:\Users\usuario\Tools\ffmpeg\ffmpeg.exe"),
    Path(r"C:\Users\usuario\tools\ffmpeg\ffmpeg.exe"),
    Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    Path(r"C:\ffmpeg\ffmpeg.exe"),
]

KNOWN_FFPROBE_PATHS = [
    Path(r"C:\Users\usuario\Tools\ffmpeg\ffprobe.exe"),
    Path(r"C:\Users\usuario\tools\ffmpeg\ffprobe.exe"),
    Path(r"C:\ffmpeg\bin\ffprobe.exe"),
    Path(r"C:\ffmpeg\ffprobe.exe"),
]


def get_ffmpeg_path() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for path in KNOWN_FFMPEG_PATHS:
        if path.exists():
            return str(path)
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def get_ffprobe_path() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    for path in KNOWN_FFPROBE_PATHS:
        if path.exists():
            return str(path)
    return None


def is_ffmpeg_available() -> bool:
    return get_ffmpeg_path() is not None


def is_ffprobe_available() -> bool:
    return get_ffprobe_path() is not None


def probe_video(video_path: Path) -> dict[str, Any]:
    """Obtiene resolución, FPS, duración, códec y presencia de audio."""
    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo no encontrado: {video_path}")

    info: dict[str, Any] = {
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "frame_count": 0,
        "duration_seconds": 0.0,
        "has_audio": False,
        "codec": None,
    }

    ffprobe_bin = get_ffprobe_path()
    if ffprobe_bin:
        cmd = [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout:
            data = json.loads(result.stdout)
            streams = data.get("streams", [])
            fmt = data.get("format", {})
            for stream in streams:
                if stream.get("codec_type") == "video" and info["width"] == 0:
                    info["width"] = int(stream.get("width", 0))
                    info["height"] = int(stream.get("height", 0))
                    info["codec"] = stream.get("codec_name")
                    r_fps = stream.get("r_frame_rate", "0/1")
                    if "/" in r_fps:
                        num, den = r_fps.split("/", 1)
                        info["fps"] = float(num) / float(den) if float(den) != 0 else 0.0
                    nb_frames = stream.get("nb_frames")
                    if nb_frames and str(nb_frames).isdigit():
                        info["frame_count"] = int(nb_frames)
                elif stream.get("codec_type") == "audio":
                    info["has_audio"] = True
            duration = fmt.get("duration")
            if duration:
                info["duration_seconds"] = float(duration)

    # Respaldo con OpenCV si ffprobe no está disponible o faltan campos
    if info["width"] == 0 or info["fps"] <= 0 or info["frame_count"] == 0:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            if info["width"] == 0:
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            if info["height"] == 0:
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if info["fps"] <= 0:
                info["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if info["frame_count"] == 0:
                info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if info["duration_seconds"] <= 0 and info["fps"] > 0 and info["frame_count"] > 0:
                info["duration_seconds"] = info["frame_count"] / info["fps"]
            cap.release()

    return info
