"""
YOLO detection/tracking extractor for local PCs and Kaggle.

Output CSV columns:
video_name,frame,time_sec,track_id,class_id,confidence,rel_x1,rel_y1,rel_x2,rel_y2

Notes:
- Coordinates are normalized relative coordinates in [0, 1].
- Detection mode writes track_id as -1.
- Tracking mode forces batch_size=1 and frame_skip=1 to preserve tracker state.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional


CSV_COLUMNS = [
    "video_name",
    "frame",
    "time_sec",
    "track_id",
    "class_id",
    "confidence",
    "rel_x1",
    "rel_y1",
    "rel_x2",
    "rel_y2",
]

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".dav"}


def import_torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Missing dependency. Install with: pip install torch") from exc
    return torch


def import_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Missing dependency. Install with: pip install opencv-python") from exc
    return cv2


def import_yolo():
    ensure_ultralytics_config_dir()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Missing dependency. Install with: pip install ultralytics") from exc
    return YOLO


def import_tqdm():
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return None
    return tqdm


class GpuMonitor:
    def __init__(self, enabled: bool, device: str, interval_sec: float = 2.0):
        self.enabled = enabled and device != "cpu"
        self.device = device
        self.interval_sec = interval_sec
        self.last_update = 0.0
        self.cached: dict[str, str] = {}

    def stats(self) -> dict[str, str]:
        if not self.enabled:
            return {}

        now = time.time()
        if now - self.last_update < self.interval_sec:
            return self.cached

        stats: dict[str, str] = {}
        stats.update(self._torch_memory_stats())
        stats.update(self._nvidia_smi_stats())
        self.cached = stats
        self.last_update = now
        return stats

    def _torch_memory_stats(self) -> dict[str, str]:
        try:
            torch = import_torch()
            if not torch.cuda.is_available():
                return {}
            device_index = current_cuda_index(self.device)
            allocated = torch.cuda.memory_allocated(device_index) / 1024**3
            reserved = torch.cuda.memory_reserved(device_index) / 1024**3
            return {
                "gpu_mem": f"{allocated:.2f}G",
                "gpu_reserved": f"{reserved:.2f}G",
            }
        except Exception:
            return {}

    def _nvidia_smi_stats(self) -> dict[str, str]:
        try:
            gpu_index = str(current_cuda_index(self.device))
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={gpu_index}",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=1,
            )
            line = result.stdout.strip().splitlines()[0]
            util, used, total = [part.strip() for part in line.split(",")]
            return {
                "gpu_util": f"{util}%",
                "gpu_used": f"{used}/{total}MB",
            }
        except Exception:
            return {}


def current_cuda_index(device: str) -> int:
    if device.isdigit():
        return int(device)
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    try:
        torch = import_torch()
        if torch.cuda.is_available():
            return torch.cuda.current_device()
    except Exception:
        pass
    return 0


def ensure_ultralytics_config_dir() -> None:
    config_dir = Path.cwd() / ".ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))


@dataclass
class ExtractConfig:
    model_path: Path
    mode: str
    video: Optional[Path]
    input_dir: Optional[Path]
    output_csv: Optional[Path]
    output_dir: Optional[Path]
    conf: float
    imgsz: int
    device: str
    half: bool
    quantize: Optional[str]
    full_gpu: bool
    batch_size: int
    frame_skip: int
    resize: bool
    resize_width: int
    resize_height: int
    visualize: bool
    tracker: str
    tracker_type: Optional[str]
    track_buffer: Optional[int]
    with_reid: Optional[bool]
    gmc_method: Optional[str]
    proximity_thresh: Optional[float]
    appearance_thresh: Optional[float]
    classes: Optional[list[int]]
    chunk_size: int
    overwrite: bool
    skip_existing: bool
    gzip_output: bool
    summary_csv: Optional[Path]
    progress: bool
    seed: int
    deterministic: bool
    max_frames: Optional[int]
    show_gpu: bool


@dataclass
class VideoSummary:
    video_name: str
    total_frames: int
    processed_frames: int
    total_rows: int
    runtime_sec: float
    processing_fps: float
    status: str
    output_csv: str


def make_config(
    model: str | Path,
    mode: str = "detect",
    video: str | Path | None = None,
    input_dir: str | Path | None = None,
    output_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
    summary_csv: str | Path | None = None,
    conf: float = 0.4,
    imgsz: int = 640,
    device: str = "auto",
    half: bool = False,
    quantize: str | int | None = None,
    full_gpu: bool = False,
    batch_size: int = 1,
    frame_skip: int = 1,
    resize: bool = False,
    resize_width: int = 960,
    resize_height: int = 540,
    visualize: bool = False,
    tracker: str = "bytetrack.yaml",
    tracker_type: str | None = None,
    track_buffer: int | None = None,
    with_reid: bool | None = None,
    gmc_method: str | None = None,
    proximity_thresh: float | None = None,
    appearance_thresh: float | None = None,
    classes: list[int] | tuple[int, ...] | None = None,
    chunk_size: int = 10000,
    overwrite: bool = False,
    skip_existing: bool = False,
    gzip_output: bool = False,
    progress: bool = True,
    seed: int = 42,
    deterministic: bool = False,
    max_frames: int | None = None,
    show_gpu: bool = True,
) -> ExtractConfig:
    """Build a validated config for notebook/local function calls."""
    config = ExtractConfig(
        model_path=Path(model),
        mode=mode,
        video=Path(video) if video is not None else None,
        input_dir=Path(input_dir) if input_dir is not None else None,
        output_csv=Path(output_csv) if output_csv is not None else None,
        output_dir=Path(output_dir) if output_dir is not None else None,
        conf=conf,
        imgsz=imgsz,
        device=device,
        half=half,
        quantize=str(quantize) if quantize is not None else None,
        full_gpu=full_gpu,
        batch_size=batch_size,
        frame_skip=frame_skip,
        resize=resize,
        resize_width=resize_width,
        resize_height=resize_height,
        visualize=visualize,
        tracker=tracker,
        tracker_type=tracker_type,
        track_buffer=track_buffer,
        with_reid=with_reid,
        gmc_method=gmc_method,
        proximity_thresh=proximity_thresh,
        appearance_thresh=appearance_thresh,
        classes=list(classes) if classes is not None else None,
        chunk_size=chunk_size,
        overwrite=overwrite,
        skip_existing=skip_existing,
        gzip_output=gzip_output,
        summary_csv=Path(summary_csv) if summary_csv is not None else None,
        progress=progress,
        seed=seed,
        deterministic=deterministic,
        max_frames=max_frames,
        show_gpu=show_gpu,
    )
    return validate_config(config)


def parse_args() -> ExtractConfig:
    parser = argparse.ArgumentParser(
        description="Extract YOLO detection/tracking results from videos into compact CSV files."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Path to a single input video.")
    source.add_argument("--input-dir", type=Path, help="Directory containing videos.")

    parser.add_argument("--model", type=Path, required=True, help="YOLO model path, e.g. best.pt.")
    parser.add_argument("--mode", choices=["detect", "track"], default="detect")

    parser.add_argument("--output-csv", type=Path, help="Output CSV for single-video mode.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for folder mode.")
    parser.add_argument("--summary-csv", type=Path, help="Optional summary CSV path.")

    parser.add_argument("--conf", type=float, default=0.4, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, 0, 1, etc.")
    parser.add_argument("--half", action="store_true", help="Backward-compatible shortcut for --quantize 16.")
    parser.add_argument("--quantize", choices=["16", "32", "fp16", "fp32"], help="Inference precision.")
    parser.add_argument(
        "--full-gpu",
        action="store_true",
        help="Speed preset: disable visualization and prefer CUDA when available.",
    )

    parser.add_argument("--batch-size", type=int, default=1, help="Detection batch size.")
    parser.add_argument("--frame-skip", type=int, default=1, help="Detection frame skip.")

    parser.add_argument("--resize", action="store_true", help="Resize frames before inference.")
    parser.add_argument("--resize-width", type=int, default=960)
    parser.add_argument("--resize-height", type=int, default=540)

    parser.add_argument("--visualize", action="store_true", help="Show annotated live preview.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="YOLO tracker config.")
    parser.add_argument("--tracker-type", choices=["bytetrack", "botsort"])
    parser.add_argument("--track-buffer", type=int)
    parser.add_argument("--with-reid", action="store_true")
    parser.add_argument("--gmc-method", choices=["none", "orb", "sift", "ecc", "sparseOptFlow"])
    parser.add_argument("--proximity-thresh", type=float)
    parser.add_argument("--appearance-thresh", type=float)
    parser.add_argument("--classes", nargs="+", type=int, help="Optional class IDs to keep.")

    parser.add_argument("--chunk-size", type=int, default=10000, help="Rows per CSV flush.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing CSV files.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip videos only when output CSV and its .done marker already exist.",
    )
    parser.add_argument("--gzip", action="store_true", help="Write .csv.gz files.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--max-frames", type=int, help="Optional source-frame limit for testing.")
    parser.add_argument("--no-gpu-stats", action="store_true", help="Hide GPU stats in tqdm.")

    args = parser.parse_args()

    config = ExtractConfig(
        model_path=args.model,
        mode=args.mode,
        video=args.video,
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        output_dir=args.output_dir,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        quantize=args.quantize,
        full_gpu=args.full_gpu,
        batch_size=args.batch_size,
        frame_skip=args.frame_skip,
        resize=args.resize,
        resize_width=args.resize_width,
        resize_height=args.resize_height,
        visualize=args.visualize,
        tracker=args.tracker,
        tracker_type=args.tracker_type,
        track_buffer=args.track_buffer,
        with_reid=True if args.with_reid else None,
        gmc_method=args.gmc_method,
        proximity_thresh=args.proximity_thresh,
        appearance_thresh=args.appearance_thresh,
        classes=args.classes,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
        skip_existing=args.skip_existing,
        gzip_output=args.gzip,
        summary_csv=args.summary_csv,
        progress=not args.no_progress,
        seed=args.seed,
        deterministic=args.deterministic,
        max_frames=args.max_frames,
        show_gpu=not args.no_gpu_stats,
    )
    return validate_config(config)


def validate_config(config: ExtractConfig) -> ExtractConfig:
    if config.mode not in {"detect", "track"}:
        raise SystemExit("--mode must be 'detect' or 'track'")

    if config.input_dir and config.input_dir.is_file():
        config.video = config.input_dir
        config.input_dir = None

    if bool(config.video) == bool(config.input_dir):
        raise SystemExit("Provide exactly one input source: video or input_dir.")

    if not config.model_path.exists():
        raise SystemExit(f"Model not found: {config.model_path}")

    if config.video and not config.video.exists():
        raise SystemExit(f"Video not found: {config.video}")

    if config.input_dir and not config.input_dir.exists():
        raise SystemExit(f"Input directory not found: {config.input_dir}")

    if config.input_dir and not config.input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {config.input_dir}")

    if config.input_dir and config.output_csv:
        raise SystemExit("Use --output-dir with --input-dir, not --output-csv.")

    if config.input_dir and not config.output_dir:
        raise SystemExit("--output-dir is required when using --input-dir.")

    if config.video and not config.output_csv:
        if config.output_dir:
            config.output_csv = output_path_for_video(
                config.video,
                config.output_dir,
                config.gzip_output,
            )
        else:
            suffix = ".csv.gz" if config.gzip_output else ".csv"
            config.output_csv = config.video.with_suffix(suffix)

    if config.video and config.output_csv and config.gzip_output:
        if not str(config.output_csv).lower().endswith(".gz"):
            config.output_csv = config.output_csv.with_name(config.output_csv.name + ".gz")

    if config.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    if config.frame_skip < 1:
        raise SystemExit("--frame-skip must be >= 1")

    if config.chunk_size < 1:
        raise SystemExit("--chunk-size must be >= 1")

    if config.imgsz < 1:
        raise SystemExit("--imgsz must be >= 1")

    if config.resize_width < 1 or config.resize_height < 1:
        raise SystemExit("--resize-width and --resize-height must be >= 1")

    if config.max_frames is not None and config.max_frames < 1:
        raise SystemExit("--max-frames must be >= 1")

    if config.half and config.quantize is None:
        config.quantize = "16"
    if config.quantize == "fp16":
        config.quantize = "16"
    if config.quantize == "fp32":
        config.quantize = "32"

    if config.full_gpu:
        config.visualize = False
        torch = import_torch()
        if config.device == "auto" and torch.cuda.is_available():
            config.device = "cuda"
        if config.mode == "detect" and config.batch_size == 1:
            config.batch_size = 16

    if config.mode == "track":
        if config.batch_size != 1:
            print("Tracking mode requires sequential frames. Forcing batch_size=1.")
            config.batch_size = 1
        if config.frame_skip != 1:
            print("Tracking mode requires every frame. Forcing frame_skip=1.")
            config.frame_skip = 1
        if config.track_buffer is not None and config.track_buffer < 1:
            raise SystemExit("--track-buffer must be >= 1")
        config.tracker = make_tracker_yaml(config)

    if config.visualize and is_headless_environment():
        print("Headless environment detected. Disabling --visualize.")
        config.visualize = False

    return config


def is_headless_environment() -> bool:
    if os.name == "nt":
        return False
    return not os.environ.get("DISPLAY")


def set_reproducibility(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    torch = import_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(device: str) -> str:
    if device == "auto":
        torch = import_torch()
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def make_tracker_yaml(config: ExtractConfig) -> str:
    if not any(
        value is not None
        for value in (
            config.tracker_type,
            config.track_buffer,
            config.with_reid,
            config.gmc_method,
            config.proximity_thresh,
            config.appearance_thresh,
        )
    ):
        return config.tracker

    tracker_type = config.tracker_type
    if tracker_type is None:
        tracker_type = "botsort" if "bot" in config.tracker.lower() else "bytetrack"

    values = default_tracker_values(tracker_type)
    if config.track_buffer is not None:
        values["track_buffer"] = config.track_buffer
    if tracker_type == "botsort":
        if config.gmc_method is not None:
            values["gmc_method"] = config.gmc_method
        if config.with_reid is not None:
            values["with_reid"] = config.with_reid
        if config.proximity_thresh is not None:
            values["proximity_thresh"] = config.proximity_thresh
        if config.appearance_thresh is not None:
            values["appearance_thresh"] = config.appearance_thresh
    elif config.with_reid:
        print("ByteTrack does not use ReID. Ignoring with_reid=True.")

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f"_{tracker_type}.yaml",
        delete=False,
        encoding="utf-8",
    )
    with handle:
        for key, value in values.items():
            handle.write(f"{key}: {format_yaml_value(value)}\n")
    return handle.name


def default_tracker_values(tracker_type: str) -> dict:
    base = {
        "tracker_type": tracker_type,
        "track_high_thresh": 0.35,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.40,
        "track_buffer": 30,
        "match_thresh": 0.80,
        "fuse_score": True,
    }
    if tracker_type == "botsort":
        base.update(
            {
                "gmc_method": "none",
                "proximity_thresh": 0.50,
                "appearance_thresh": 0.80,
                "with_reid": False,
                "model": "auto",
            }
        )
    return base


def format_yaml_value(value) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "null"
    return str(value)


def iter_videos(input_dir: Path) -> Iterator[Path]:
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            yield path


def output_path_for_video(video_path: Path, output_dir: Path, gzip_output: bool) -> Path:
    suffix = ".csv.gz" if gzip_output else ".csv"
    return output_dir / f"{video_path.stem}{suffix}"


def done_marker_path(output_csv: Path) -> Path:
    return output_csv.with_name(output_csv.name + ".done")


def open_text_csv(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode, newline="", encoding="utf-8")
    return open(path, mode, newline="", encoding="utf-8")


def write_rows(path: Path, rows: list[dict], write_header: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_text_csv(path, "at") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


class CsvStreamWriter:
    def __init__(self, path: Path):
        self.path = path
        self.file_obj = None
        self.writer = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file_obj = open_text_csv(self.path, "wt")
        self.writer = csv.DictWriter(self.file_obj, fieldnames=CSV_COLUMNS)
        self.writer.writeheader()
        self.file_obj.flush()
        return self

    def writerows(self, rows: list[dict]) -> None:
        if not rows:
            return
        assert self.writer is not None
        assert self.file_obj is not None
        self.writer.writerows(rows)
        rows.clear()
        self.file_obj.flush()

    def __exit__(self, exc_type, exc, tb):
        if self.file_obj is not None:
            self.file_obj.close()
        return False


def write_summary(path: Path, summaries: list[VideoSummary], append: bool = True) -> None:
    if not summaries:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(VideoSummary.__dataclass_fields__.keys())
    write_header = not path.exists() or not append
    mode = "at" if append else "wt"

    with open(path, mode, newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.__dict__)


def load_model(config: ExtractConfig):
    device = resolve_device(config.device)
    if device == "cpu" and config.quantize == "16":
        print("FP16 is not supported on CPU. Disabling quantize=16.")
        config.quantize = None

    print(f"Loading model: {config.model_path}")
    print(f"Device: {device}")

    YOLO = import_yolo()
    model = YOLO(str(config.model_path))
    if device == "cuda" or device.startswith("cuda:"):
        model.to(device)

    return model, device


def extract_video(
    model,
    device: str,
    config: ExtractConfig,
    video_path: Path,
    output_csv: Path,
) -> VideoSummary:
    cv2 = import_cv2()
    done_marker = done_marker_path(output_csv)
    if output_csv.exists():
        if config.skip_existing and done_marker.exists():
            print(f"Skipping existing output: {output_csv}")
            return VideoSummary(
                video_name=video_path.name,
                total_frames=0,
                processed_frames=0,
                total_rows=0,
                runtime_sec=0.0,
                processing_fps=0.0,
                status="skipped_existing",
                output_csv=str(output_csv),
            )
        if not config.overwrite and not config.skip_existing:
            raise SystemExit(
                f"Output exists: {output_csv}. Use --overwrite or --skip-existing."
            )
        if config.skip_existing and not done_marker.exists():
            print(f"Found incomplete output, reprocessing: {output_csv}")
        output_csv.unlink()
    if done_marker.exists():
        done_marker.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return VideoSummary(
            video_name=video_path.name,
            total_frames=0,
            processed_frames=0,
            total_rows=0,
            runtime_sec=0.0,
            processing_fps=0.0,
            status="failed_open",
            output_csv=str(output_csv),
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rows: list[dict] = []
    frames_batch = []
    frame_ids_batch = []
    total_rows = 0
    processed_frames = 0
    start_time = time.time()

    print(f"\nProcessing: {video_path.name}")
    print(f"Output: {output_csv}")
    print(f"Total frames: {total_frames}")

    gpu_monitor = GpuMonitor(config.show_gpu, device)
    tqdm = import_tqdm() if config.progress else None
    progress_bar = None
    if tqdm is not None:
        progress_total = total_frames if total_frames > 0 else None
        if progress_total is not None and config.max_frames is not None:
            progress_total = min(progress_total, config.max_frames)
        progress_bar = tqdm(
            total=progress_total,
            desc=video_path.name,
            unit="frame",
            dynamic_ncols=True,
        )

    writer = None
    try:
        writer = CsvStreamWriter(output_csv)
        writer.__enter__()
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if config.max_frames is not None and frame_id >= config.max_frames:
                break

            if progress_bar is not None:
                progress_bar.update(1)

            if frame_id % config.frame_skip != 0:
                continue

            if config.resize:
                frame = cv2.resize(frame, (config.resize_width, config.resize_height))

            frames_batch.append(frame)
            frame_ids_batch.append(frame_id)

            if len(frames_batch) < config.batch_size:
                continue

            new_rows, results = run_inference_batch(
                model=model,
                frames=frames_batch,
                frame_ids=frame_ids_batch,
                fps=fps,
                video_name=video_path.name,
                config=config,
                device=device,
            )
            rows.extend(new_rows)
            total_rows += len(new_rows)
            processed_frames += len(frames_batch)

            if config.visualize:
                show_results(frames_batch, frame_ids_batch, results)

            frames_batch.clear()
            frame_ids_batch.clear()

            if len(rows) >= config.chunk_size:
                writer.writerows(rows)

            if progress_bar is not None:
                elapsed = time.time() - start_time
                speed = processed_frames / elapsed if elapsed > 0 else 0.0
                postfix = {
                    "processed": processed_frames,
                    "rows": total_rows,
                    "proc_fps": f"{speed:.2f}",
                }
                postfix.update(gpu_monitor.stats())
                progress_bar.set_postfix(postfix)

        if frames_batch:
            new_rows, results = run_inference_batch(
                model=model,
                frames=frames_batch,
                frame_ids=frame_ids_batch,
                fps=fps,
                video_name=video_path.name,
                config=config,
                device=device,
            )
            rows.extend(new_rows)
            total_rows += len(new_rows)
            processed_frames += len(frames_batch)

            if config.visualize:
                show_results(frames_batch, frame_ids_batch, results)

        if rows:
            writer.writerows(rows)
        done_marker.write_text("ok\n", encoding="utf-8")

        runtime_sec = time.time() - start_time
        processing_fps = processed_frames / runtime_sec if runtime_sec > 0 else 0.0
        if progress_bar is None:
            print_progress(processed_frames, total_frames, total_rows, start_time, final=True)
        else:
            postfix = {
                "processed": processed_frames,
                "rows": total_rows,
                "proc_fps": f"{processing_fps:.2f}",
            }
            postfix.update(gpu_monitor.stats())
            progress_bar.set_postfix(postfix)

        return VideoSummary(
            video_name=video_path.name,
            total_frames=total_frames,
            processed_frames=processed_frames,
            total_rows=total_rows,
            runtime_sec=round(runtime_sec, 3),
            processing_fps=round(processing_fps, 3),
            status="ok",
            output_csv=str(output_csv),
        )
    except KeyboardInterrupt:
        if rows:
            if writer is not None:
                writer.writerows(rows)
            print(f"Interrupted. Flushed completed rows to: {output_csv}")
        raise
    except Exception:
        if rows:
            if writer is not None:
                writer.writerows(rows)
            print(f"Error occurred. Flushed completed rows to: {output_csv}")
        raise
    finally:
        if writer is not None:
            writer.__exit__(None, None, None)
        if progress_bar is not None:
            progress_bar.close()
        cap.release()
        if config.visualize:
            cv2.destroyAllWindows()


def run_inference_batch(
    model,
    frames: list,
    frame_ids: list[int],
    fps: float,
    video_name: str,
    config: ExtractConfig,
    device: str,
) -> tuple[list[dict], list]:
    torch = import_torch()
    inference_kwargs = {
        "device": device,
        "conf": config.conf,
        "imgsz": config.imgsz,
        "verbose": False,
        "classes": config.classes,
    }
    if config.quantize is not None:
        inference_kwargs["quantize"] = int(config.quantize)

    with torch.no_grad():
        if config.mode == "track":
            results = model.track(
                frames,
                persist=True,
                tracker=config.tracker,
                **inference_kwargs,
            )
        else:
            results = model.predict(
                frames,
                **inference_kwargs,
            )

    rows: list[dict] = []
    for result, frame_id in zip(results, frame_ids):
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue

        rel_xyxy = boxes.xyxyn.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()

        if config.mode == "track" and boxes.id is not None:
            track_ids = boxes.id.detach().cpu().numpy()
        else:
            track_ids = [-1] * len(boxes)

        for xyxy, conf, class_id, track_id in zip(rel_xyxy, confs, classes, track_ids):
            rows.append(
                {
                    "video_name": video_name,
                    "frame": frame_id,
                    "time_sec": round(frame_id / fps, 3),
                    "track_id": int(track_id),
                    "class_id": int(class_id),
                    "confidence": round(float(conf), 3),
                    "rel_x1": round(float(xyxy[0]), 6),
                    "rel_y1": round(float(xyxy[1]), 6),
                    "rel_x2": round(float(xyxy[2]), 6),
                    "rel_y2": round(float(xyxy[3]), 6),
                }
            )
    return rows, results


def show_results(frames: list, frame_ids: list[int], results: list) -> None:
    cv2 = import_cv2()
    for frame, frame_id, result in zip(frames, frame_ids, results):
        annotated = result.plot()
        cv2.putText(
            annotated,
            f"Frame: {frame_id}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
        )
        cv2.imshow("YOLO Extractor", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            raise KeyboardInterrupt


def print_progress(
    processed_frames: int,
    total_frames: int,
    total_rows: int,
    start_time: float,
    final: bool = False,
) -> None:
    elapsed = time.time() - start_time
    fps = processed_frames / elapsed if elapsed > 0 else 0.0
    prefix = "Done" if final else "Progress"
    if total_frames > 0:
        pct = processed_frames / total_frames * 100
        print(
            f"{prefix}: {processed_frames}/{total_frames} frames "
            f"({pct:.1f}%), rows={total_rows}, speed={fps:.2f} FPS"
        )
    else:
        print(f"{prefix}: {processed_frames} frames, rows={total_rows}, speed={fps:.2f} FPS")


def build_jobs(config: ExtractConfig) -> list[tuple[Path, Path]]:
    if config.video:
        assert config.output_csv is not None
        return [(config.video, config.output_csv)]

    assert config.input_dir is not None
    assert config.output_dir is not None
    config.output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (video_path, output_path_for_video(video_path, config.output_dir, config.gzip_output))
        for video_path in iter_videos(config.input_dir)
    ]
    if not jobs:
        raise SystemExit(f"No videos found in: {config.input_dir}")
    return jobs


def default_summary_path(config: ExtractConfig) -> Optional[Path]:
    if config.summary_csv:
        return config.summary_csv
    if config.output_dir:
        return config.output_dir / "summary.csv"
    return None


def run_extraction(config: ExtractConfig) -> list[VideoSummary]:
    set_reproducibility(config.seed, config.deterministic)
    jobs = build_jobs(config)
    model, device = load_model(config)

    summaries: list[VideoSummary] = []
    summary_path = default_summary_path(config)

    for index, (video_path, output_csv) in enumerate(jobs, start=1):
        print(f"\nJob {index}/{len(jobs)}")
        try:
            summary = extract_video(model, device, config, video_path, output_csv)
        except KeyboardInterrupt:
            print("\nStopped by user.")
            raise
        except Exception as exc:
            print(f"Failed: {video_path.name}: {exc}", file=sys.stderr)
            summary = VideoSummary(
                video_name=video_path.name,
                total_frames=0,
                processed_frames=0,
                total_rows=0,
                runtime_sec=0.0,
                processing_fps=0.0,
                status=f"failed: {exc}",
                output_csv=str(output_csv),
            )

        summaries.append(summary)
        if summary_path:
            write_summary(summary_path, [summary], append=True)

    print("\nAll jobs finished.")
    if summary_path:
        print(f"Summary CSV: {summary_path}")

    return summaries


def extract_yolo(
    model: str | Path,
    mode: str = "detect",
    video: str | Path | None = None,
    input_dir: str | Path | None = None,
    output_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
    summary_csv: str | Path | None = None,
    conf: float = 0.4,
    imgsz: int = 640,
    device: str = "auto",
    half: bool = False,
    quantize: str | int | None = None,
    full_gpu: bool = False,
    batch_size: int = 1,
    frame_skip: int = 1,
    resize: bool = False,
    resize_width: int = 960,
    resize_height: int = 540,
    visualize: bool = False,
    tracker: str = "bytetrack.yaml",
    tracker_type: str | None = None,
    track_buffer: int | None = None,
    with_reid: bool | None = None,
    gmc_method: str | None = None,
    proximity_thresh: float | None = None,
    appearance_thresh: float | None = None,
    classes: list[int] | tuple[int, ...] | None = None,
    chunk_size: int = 10000,
    overwrite: bool = False,
    skip_existing: bool = False,
    gzip_output: bool = False,
    progress: bool = True,
    seed: int = 42,
    deterministic: bool = False,
    max_frames: int | None = None,
    show_gpu: bool = True,
) -> list[VideoSummary]:
    """
    Run extraction from Python/Kaggle notebooks.

    Fast detection example:
        summaries = extract_yolo(
            model="/kaggle/input/my-model/best.pt",
            input_dir="/kaggle/input/videos",
            output_dir="/kaggle/working/csv",
            mode="detect",
            batch_size=16,
            full_gpu=True,
            gzip_output=True,
        )

    Vehicle tracking, 12 FPS:
        summaries = extract_yolo(
            model="vehicle_best.pt",
            input_dir="videos",
            output_dir="vehicle_csv",
            mode="track",
            tracker_type="bytetrack",
            track_buffer=48,
            full_gpu=True,
        )

    Person tracking, 25 FPS with occlusion:
        summaries = extract_yolo(
            model="person_best.pt",
            input_dir="videos",
            output_dir="person_csv",
            mode="track",
            tracker_type="botsort",
            track_buffer=75,
            with_reid=True,
            gmc_method="none",
            full_gpu=True,
        )
    """
    config = make_config(
        model=model,
        mode=mode,
        video=video,
        input_dir=input_dir,
        output_csv=output_csv,
        output_dir=output_dir,
        summary_csv=summary_csv,
        conf=conf,
        imgsz=imgsz,
        device=device,
        half=half,
        quantize=quantize,
        full_gpu=full_gpu,
        batch_size=batch_size,
        frame_skip=frame_skip,
        resize=resize,
        resize_width=resize_width,
        resize_height=resize_height,
        visualize=visualize,
        tracker=tracker,
        tracker_type=tracker_type,
        track_buffer=track_buffer,
        with_reid=with_reid,
        gmc_method=gmc_method,
        proximity_thresh=proximity_thresh,
        appearance_thresh=appearance_thresh,
        classes=classes,
        chunk_size=chunk_size,
        overwrite=overwrite,
        skip_existing=skip_existing,
        gzip_output=gzip_output,
        progress=progress,
        seed=seed,
        deterministic=deterministic,
        max_frames=max_frames,
        show_gpu=show_gpu,
    )
    return run_extraction(config)


def main() -> int:
    config = parse_args()
    try:
        run_extraction(config)
        return 0
    except KeyboardInterrupt:
        return 130


def is_notebook_launcher() -> bool:
    launcher = Path(sys.argv[0]).name.lower()
    return launcher in {"ipykernel_launcher.py", "colab_kernel_launcher.py"}


def should_run_cli() -> bool:
    if is_notebook_launcher():
        return False
    return "__file__" in globals()


if __name__ == "__main__" and should_run_cli():
    raise SystemExit(main())
