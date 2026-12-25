# AI Video Background Remover

Motor modular de eliminación inteligente de fondos y extracción de objetos en vídeo basado en **extracción obligatoria de fotogramas**, procesamiento por lotes sin cargar todo el vídeo en RAM y reconstrucción con transparencia real.

## Arquitectura modular

Cada etapa funciona de forma independiente con entradas y salidas claras:

| Etapa | Motor | Estado |
| --- | --- | --- |
| 1. Vídeo y metadatos | `VideoEngine` (`backend/engines/video_engine.py`) | Activo (FFprobe + OpenCV) |
| 2. Extracción de fotogramas y audio | `FrameExtractionEngine` (`backend/engines/frame_extraction_engine.py`) | Activo (FFmpeg, `manifest.json` reanudable) |
| 3. Selección multi-objeto | `SelectionEngine` (`backend/engines/selection_engine.py`) | GrabCut activo + adaptador real **SAM 2.1** |
| 4. Propagación y seguimiento | `TrackingEngine` (`backend/engines/tracking_engine.py`) | Adaptador real **SAM 2.1 Video Predictor** + detección de pérdidas/oclusiones |
| 5. Profundidad | `DepthEngine` (`backend/engines/depth_engine.py`) | Adaptadores reales **Depth Anything V2** (PyTorch/ONNX) y **Video Depth Anything** |
| 6. Alpha Matting | `MattingEngine` (`backend/engines/matting_engine.py`) | Adaptador real **PyMatting** (CF/KNN/LKM) + `guided_filter` OpenCV explícito |
| 7. Consistencia temporal | `TemporalEngine` (`backend/engines/temporal_engine.py`) | **Farneback** activo + adaptador real **RAFT** + estabilización adaptativa por IoU |
| 8. Composición | `CompositionEngine` (`backend/engines/composition_engine.py`) | Activo (prioridad manual garantizada) |
| 9. Exportación transparente | `ExportEngine` (`backend/engines/export_engine.py`) | Activo (**WebM VP9 `yuva420p`**, **MOV ProRes 4444 `yuva444p10le`**, PNG RGBA) |

> Sin simulación: cuando un modelo neuronal (`torch`, `sam2`, `pymatting`, checkpoints `.pt`/`.pth`/`.onnx`) no está instalado, su adaptador informa `available: false` y lanza `ModelNotAvailableError` (HTTP 503).

## Estructura de almacenamiento por vídeo

```text
processing/
└── <video_id>/
    ├── manifest.json          # FPS, resolución, duración, timestamps y audio
    ├── original/
    ├── audio/
    │   └── original_audio.m4a
    ├── frames/
    │   ├── frame_000001.png
    │   └── frame_000002.png
    ├── masks/
    ├── depth/
    │   └── frame_000001.png
    ├── matting/
    │   └── <object_id>/
    │       └── frame_000001.png
    └── output/
        ├── rgba_sequence/
        └── output_alpha.webm | output_alpha.mov
```

## Requisitos e instalación

- Python 3.11+ (compatible con 3.10+)
- **FFmpeg** y **FFprobe** en el `PATH`

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Modelos de IA opcionales y rutas de checkpoints

Coloca los pesos en `models/` (o sobreescribe rutas con variables de entorno `AVBR_*`):

| Modelo | Variable de entorno | Ruta por defecto |
| --- | --- | --- |
| SAM 2.1 | `AVBR_SAM2_CHECKPOINT` | `models/sam2/sam2.1_hiera_large.pt` |
| Depth Anything V2 | `AVBR_DEPTH_CHECKPOINT` | `models/depth/depth_anything_v2_vitl.pth` |
| Video Depth Anything | `AVBR_VIDEO_DEPTH_CHECKPOINT` | `models/depth/video_depth_anything_vitl.pth` |
| RAFT Optical Flow | `AVBR_RAFT_CHECKPOINT` | `models/raft/raft_large.pth` |
| Alpha Matting | `AVBR_MATTING_CHECKPOINT` | `models/matting/matting_model.pth` |

Instalación típica con GPU NVIDIA (CUDA):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install pymatting
pip install git+https://github.com/facebookresearch/sam2.git
# Opcional ONNX Runtime:
pip install onnxruntime-gpu
```

## Ejecución

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

- Interfaz web: `http://localhost:8000`
- Documentación OpenAPI: `http://localhost:8000/docs`

## Endpoints principales

- `GET /api/health` — estado del servidor y FFmpeg/FFprobe.
- `GET /api/processing/engines` — disponibilidad real de cada motor.
- `POST /api/videos/upload` — importa vídeo y extrae metadatos.
- `POST /api/frames/{video_id}/extract` — extrae fotogramas y audio en `processing/{video_id}/` (reanudable).
- `GET /api/frames/{video_id}/manifest` — timestamps y registro completo de fotogramas.
- `POST /api/selection/{video_id}/objects` — crea un objeto independiente.
- `POST /api/selection/{video_id}/objects/{object_id}/points` — añade puntos `+`/`-` y segmenta (`grabcut` o `sam2`).
- `DELETE /api/selection/{video_id}/objects/{object_id}/points/{frame_index}` — limpia puntos/máscara del frame.
- `PUT /api/selection/{video_id}/objects/{object_id}/mask/{frame_index}` — sube corrección manual de máscara.
- `POST /api/processing/{video_id}/track` — propaga máscaras con SAM 2.1 y genera `tracking_report.json`.
- `POST /api/processing/{video_id}/depth` — estima mapas de profundidad por lotes.
- `POST /api/processing/{video_id}/matting` — refina máscaras (`pymatting`, `guided_filter` o `feather`).
- `POST /api/processing/{video_id}/temporal` — estabilización temporal adaptativa (`farneback` o `raft`).
- `GET /api/processing/{video_id}/status` — estado real de artefactos en disco para reanudar.
- `POST /api/export/{video_id}` — compone RGBA y reconstruye `webm_vp9`, `mov_prores` o `png_sequence`.

## Pruebas

```bash
pytest -v
# o sin pytest:
python3 -m unittest discover -s tests -v
```

## Capacitor / Android

La carpeta `frontend/` usa únicamente HTML, CSS y JavaScript sin dependencias pesadas:
1. Define la URL del servidor en `frontend/js/api.js` (`window.APP_API_BASE`).
2. Configura `"webDir": "frontend"` en `capacitor.config.json`.
3. Ejecuta `npx cap sync android`.
