"""Timestamp-aware YOLO video extractor.

The extractor decodes videos with PyAV so presentation timestamps (PTS) are
available, corrects every decoded frame to a configured inference size in
memory, and writes one detection CSV per video.

Detection CSV columns are intentionally limited to:
    video_name, frame, time_sec_frame_fps, time_sec_pts_raw,
    track_id, class_id, confidence, rel_x1, rel_y1, rel_x2, rel_y2

Both time columns are relative to the beginning of the decoded video. Raw PTS
is preserved; it is not repaired or forced to be monotonic.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Optional, Sequence


CSV_COLUMNS = [
    "video_name",
    "frame",
    "time_sec_frame_fps",
    "time_sec_pts_raw",
    "track_id",
    "class_id",
    "confidence",
    "rel_x1",
    "rel_y1",
    "rel_x2",
    "rel_y2",
]

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".dav"}
FILENAME_TIMESTAMP_PATTERN = re.compile(r"(?<!\d)(\d{14})(?!\d)")


@dataclass
class VideoSummary:
    source_path: str
    video_name: str
    input_width: int
    input_height: int
    inference_width: int
    inference_height: int
    fps_used: float
    time_base: str
    decoded_frames: int
    detection_rows: int
    first_pts: str
    last_pts: str
    last_time_sec_pts_raw: str
    duplicate_pts_steps: int
    backward_pts_steps: int
    missing_pts_frames: int
    runtime_sec: float
    processing_fps: float
    status: str
    output_csv: str
    error: str


def ensure_ultralytics_config_dir() -> None:
    """Keep Ultralytics settings in a writable, project-local directory."""
    if "YOLO_CONFIG_DIR" not in os.environ:
        config_dir = Path(__file__).resolve().parent / ".ultralytics_config"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(config_dir)


def import_dependencies():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required. Install it with: pip install av") from exc

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required. Install it with: pip install opencv-python") from exc

    ensure_ultralytics_config_dir()
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Ultralytics are required. Install them before running extraction."
        ) from exc

    return av, cv2, torch, YOLO


def resolve_device(device: str, torch) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def choose_fps(stream, fallback_fps: float) -> float:
    for candidate in (
        getattr(stream, "average_rate", None),
        getattr(stream, "guessed_rate", None),
        getattr(stream, "base_rate", None),
    ):
        if candidate is not None:
            try:
                value = float(candidate)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if value > 0:
                return value
    return float(fallback_fps)


def duration_seconds_from_filename(video_path: Path) -> Optional[float]:
    """Read the final two YYYYMMDDhhmmss timestamps from a CCTV filename."""
    matches = FILENAME_TIMESTAMP_PATTERN.findall(video_path.stem)
    if len(matches) < 2:
        return None
    try:
        started = datetime.strptime(matches[-2], "%Y%m%d%H%M%S")
        ended = datetime.strptime(matches[-1], "%Y%m%d%H%M%S")
    except ValueError:
        return None
    duration = (ended - started).total_seconds()
    return duration if duration > 0 else None


def estimate_progress_total(
    *,
    container,
    stream,
    video_path: Path,
    fps: float,
    max_frames: Optional[int],
    av_time_base: float,
) -> tuple[Optional[int], str, bool]:
    """Return frame total, source label, and whether the value is estimated."""
    indexed_frames = int(getattr(stream, "frames", 0) or 0)
    if max_frames is not None:
        total = min(indexed_frames, max_frames) if indexed_frames > 0 else max_frames
        return max(1, total), "max_frames", False
    if indexed_frames > 0:
        return indexed_frames, "stream index", False

    container_duration = getattr(container, "duration", None)
    if container_duration is not None and av_time_base > 0:
        duration_seconds = float(container_duration) / av_time_base
        if 0 < duration_seconds <= 14 * 24 * 60 * 60:
            return max(1, int(round(duration_seconds * fps))), "container duration", True

    filename_duration = duration_seconds_from_filename(video_path)
    if filename_duration is not None:
        return max(1, int(round(filename_duration * fps))), "filename duration", True

    return None, "unknown duration", True


def iter_videos(input_dir: Path) -> Iterable[Path]:
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            yield path


def detection_output_path(video_path: Path, input_dir: Path, output_dir: Path) -> Path:
    relative = video_path.relative_to(input_dir)
    return output_dir / relative.parent / f"{relative.stem}_detections.csv"


def done_marker_path(output_csv: Path) -> Path:
    return output_csv.with_name(output_csv.name + ".done")


def default_tracker_values(tracker_type: str) -> dict:
    values = {
        "tracker_type": tracker_type,
        "track_high_thresh": 0.35,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.40,
        "track_buffer": 30,
        "match_thresh": 0.80,
        "fuse_score": True,
    }
    if tracker_type == "botsort":
        values.update(
            {
                "gmc_method": "none",
                "proximity_thresh": 0.50,
                "appearance_thresh": 0.80,
                "with_reid": False,
                "model": "auto",
            }
        )
    return values


def yaml_value(value) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "null"
    return str(value)


def make_tracker_yaml(
    tracker_type: str,
    track_buffer: int,
    with_reid: bool,
    gmc_method: str,
) -> Path:
    tracker_type = tracker_type.lower()
    if tracker_type not in {"bytetrack", "botsort"}:
        raise ValueError("tracker_type must be 'bytetrack' or 'botsort'")

    values = default_tracker_values(tracker_type)
    values["track_buffer"] = int(track_buffer)
    if tracker_type == "botsort":
        values["with_reid"] = bool(with_reid)
        values["gmc_method"] = gmc_method
    elif with_reid:
        print("Note: ByteTrack does not use ReID; with_reid=True is ignored.")

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f"_{tracker_type}.yaml",
        prefix="buet_tracker_",
        delete=False,
        encoding="utf-8",
    )
    path = Path(handle.name)
    with handle:
        for key, value in values.items():
            handle.write(f"{key}: {yaml_value(value)}\n")
    return path


def reset_tracker(model) -> None:
    """Reset tracker state between videos without duplicating callbacks.

    Ultralytics registers tracking callbacks on the model the first time
    ``model.track`` is used.  Discarding only ``model.predictor`` causes a new
    callback pair to be registered for every subsequent video.  Those stacked
    post-processing callbacks repeatedly filter the same detections and can
    leave only a few boxes in later videos.
    """
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None)
    if trackers:
        all_reset = True
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()
            else:
                all_reset = False
        if all_reset:
            return

    # Compatibility fallback for an Ultralytics version whose tracker object
    # does not expose reset().  Remove registered tracker callbacks before a
    # fresh predictor is allowed to register exactly one new callback pair.
    reset_callbacks = getattr(model, "reset_callbacks", None)
    if callable(reset_callbacks):
        reset_callbacks()
    if hasattr(model, "predictor"):
        model.predictor = None


def safe_remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


class CsvChunkWriter:
    """Buffer detection rows and flush complete chunks to one open CSV file."""

    def __init__(self, path: Path, chunk_size: int):
        self.path = path
        self.chunk_size = chunk_size
        self.file_obj = None
        self.writer = None
        self.rows: list[dict] = []

    def __enter__(self):
        self.file_obj = self.path.open("w", newline="", encoding="utf-8-sig")
        self.writer = csv.DictWriter(self.file_obj, fieldnames=CSV_COLUMNS)
        self.writer.writeheader()
        self.file_obj.flush()
        return self

    def add(self, rows: Sequence[dict]) -> None:
        if not rows:
            return
        self.rows.extend(rows)
        if len(self.rows) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if self.file_obj is None or self.writer is None:
            return
        if self.rows:
            self.writer.writerows(self.rows)
            self.rows.clear()
        self.file_obj.flush()

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.flush()
        finally:
            if self.file_obj is not None:
                self.file_obj.close()
        return False


def write_summary_upsert(path: Path, summary: VideoSummary) -> None:
    """Keep one current summary row per source video."""
    fieldnames = [field.name for field in fields(VideoSummary)]
    existing: dict[str, dict[str, str]] = {}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as file_obj:
            for row in csv.DictReader(file_obj):
                source_path = row.get("source_path", "")
                if source_path:
                    existing[source_path] = row

    if summary.status != "skipped_existing" or summary.source_path not in existing:
        existing[summary.source_path] = {
            key: str(value) for key, value in asdict(summary).items()
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for source_path in sorted(existing):
            row = existing[source_path]
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    temporary.replace(path)


def empty_summary(
    video_path: Path,
    output_csv: Path,
    inference_width: int,
    inference_height: int,
    status: str,
    error: str = "",
) -> VideoSummary:
    return VideoSummary(
        source_path=str(video_path.resolve()),
        video_name=video_path.name,
        input_width=0,
        input_height=0,
        inference_width=inference_width,
        inference_height=inference_height,
        fps_used=0.0,
        time_base="",
        decoded_frames=0,
        detection_rows=0,
        first_pts="",
        last_pts="",
        last_time_sec_pts_raw="",
        duplicate_pts_steps=0,
        backward_pts_steps=0,
        missing_pts_frames=0,
        runtime_sec=0.0,
        processing_fps=0.0,
        status=status,
        output_csv=str(output_csv.resolve()),
        error=error,
    )


def result_rows(
    result,
    video_name: str,
    frame_index: int,
    time_sec_frame_fps: float,
    time_sec_pts_raw: Optional[float],
    mode: str,
) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    relative_boxes = boxes.xyxyn.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    class_ids = boxes.cls.detach().cpu().numpy()
    if mode == "track" and boxes.id is not None:
        track_ids = boxes.id.detach().cpu().numpy()
    else:
        track_ids = [-1] * len(boxes)

    pts_value: str | float
    if time_sec_pts_raw is None:
        pts_value = ""
    else:
        pts_value = round(time_sec_pts_raw, 6)

    rows = []
    for xyxy, confidence, class_id, track_id in zip(
        relative_boxes, confidences, class_ids, track_ids
    ):
        rows.append(
            {
                "video_name": video_name,
                "frame": frame_index,
                "time_sec_frame_fps": round(time_sec_frame_fps, 6),
                "time_sec_pts_raw": pts_value,
                "track_id": int(track_id),
                "class_id": int(class_id),
                "confidence": round(float(confidence), 6),
                "rel_x1": round(float(xyxy[0]), 6),
                "rel_y1": round(float(xyxy[1]), 6),
                "rel_x2": round(float(xyxy[2]), 6),
                "rel_y2": round(float(xyxy[3]), 6),
            }
        )
    return rows


def extract_video(
    *,
    model,
    video_path: Path,
    output_csv: Path,
    tracker_yaml: Path,
    mode: str,
    device: str,
    conf: float,
    imgsz: int,
    half: bool,
    classes: Optional[Sequence[int]],
    chunk_size: int,
    resize_width: int,
    resize_height: int,
    fallback_fps: float,
    max_frames: Optional[int],
    skip_existing: bool,
    overwrite: bool,
    progress: bool,
) -> VideoSummary:
    av, cv2, torch, _ = import_dependencies()
    marker = done_marker_path(output_csv)

    if output_csv.exists() and marker.exists() and skip_existing:
        marker_value = marker.read_text(encoding="utf-8").strip()
        expected_marker = (
            "complete" if max_frames is None else f"dry_test:max_frames={max_frames}"
        )
        if marker_value == expected_marker:
            print(f"Skipping completed video: {video_path.name}")
            return empty_summary(
                video_path,
                output_csv,
                resize_width,
                resize_height,
                "skipped_existing",
            )
        print(f"Completion marker does not match this run; reprocessing: {video_path.name}")
    if output_csv.exists() and not overwrite and not skip_existing:
        raise FileExistsError(
            f"Output exists: {output_csv}. Use overwrite=True or skip_existing=True."
        )

    safe_remove(output_csv)
    safe_remove(marker)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    reset_tracker(model)

    start_time = time.perf_counter()
    container = None
    progress_bar = None
    decoded_frames = 0
    detection_rows = 0
    input_width = 0
    input_height = 0
    fps = fallback_fps
    time_base: Optional[Fraction] = None
    first_pts: Optional[int] = None
    last_pts: Optional[int] = None
    previous_pts_time: Optional[float] = None
    last_pts_time: Optional[float] = None
    duplicate_pts_steps = 0
    backward_pts_steps = 0
    missing_pts_frames = 0

    try:
        container = av.open(str(video_path))
        if not container.streams.video:
            raise RuntimeError("No video stream found")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = choose_fps(stream, fallback_fps)
        time_base = stream.time_base
        input_width = int(stream.codec_context.width or 0)
        input_height = int(stream.codec_context.height or 0)

        if progress:
            try:
                from tqdm import tqdm

                total, total_source, total_is_estimated = estimate_progress_total(
                    container=container,
                    stream=stream,
                    video_path=video_path,
                    fps=fps,
                    max_frames=max_frames,
                    av_time_base=float(av.time_base),
                )
                total_text = "unknown" if total is None else f"{total:,}"
                estimate_prefix = "~" if total_is_estimated and total is not None else ""
                print(
                    f"Progress total: {estimate_prefix}{total_text} frames "
                    f"({total_source})"
                )
                progress_bar = tqdm(
                    total=total,
                    desc=video_path.name,
                    unit="frame",
                    dynamic_ncols=True,
                )
            except ImportError:
                progress_bar = None

        inference_kwargs = {
            "device": device,
            "conf": conf,
            "imgsz": imgsz,
            "verbose": False,
            "classes": list(classes) if classes is not None else None,
            "half": bool(half and device != "cpu"),
        }

        with CsvChunkWriter(output_csv, chunk_size) as csv_writer:
            for frame_index, av_frame in enumerate(container.decode(stream)):
                if max_frames is not None and frame_index >= max_frames:
                    break

                decoded_frames += 1
                if progress_bar is not None:
                    progress_bar.update(1)

                frame_pts = av_frame.pts
                time_sec_pts_raw: Optional[float] = None
                if frame_pts is None or time_base is None:
                    missing_pts_frames += 1
                else:
                    if first_pts is None:
                        first_pts = int(frame_pts)
                    last_pts = int(frame_pts)
                    time_sec_pts_raw = float((int(frame_pts) - first_pts) * time_base)
                    last_pts_time = time_sec_pts_raw
                    if previous_pts_time is not None:
                        delta = time_sec_pts_raw - previous_pts_time
                        if abs(delta) <= 1e-12:
                            duplicate_pts_steps += 1
                        elif delta < 0:
                            backward_pts_steps += 1
                    previous_pts_time = time_sec_pts_raw

                bgr_frame = av_frame.to_ndarray(format="bgr24")
                if bgr_frame.shape[1] != resize_width or bgr_frame.shape[0] != resize_height:
                    bgr_frame = cv2.resize(
                        bgr_frame,
                        (resize_width, resize_height),
                        interpolation=cv2.INTER_AREA
                        if bgr_frame.shape[1] >= resize_width
                        and bgr_frame.shape[0] >= resize_height
                        else cv2.INTER_LINEAR,
                    )

                time_sec_frame_fps = frame_index / fps
                with torch.inference_mode():
                    if mode == "track":
                        results = model.track(
                            bgr_frame,
                            persist=True,
                            tracker=str(tracker_yaml),
                            **inference_kwargs,
                        )
                    else:
                        results = model.predict(bgr_frame, **inference_kwargs)

                if not results:
                    continue
                rows = result_rows(
                    results[0],
                    video_path.name,
                    frame_index,
                    time_sec_frame_fps,
                    time_sec_pts_raw,
                    mode,
                )
                if rows:
                    csv_writer.add(rows)
                    detection_rows += len(rows)

                if decoded_frames % 1000 == 0:
                    if progress_bar is not None:
                        elapsed = time.perf_counter() - start_time
                        progress_bar.set_postfix(
                            detections=detection_rows,
                            proc_fps=f"{decoded_frames / elapsed:.2f}",
                        )

        if progress_bar is not None and progress_bar.total != decoded_frames:
            progress_bar.total = decoded_frames
            progress_bar.refresh()

        marker_value = (
            "complete" if max_frames is None else f"dry_test:max_frames={max_frames}"
        )
        marker.write_text(marker_value + "\n", encoding="utf-8")
        status = "dry_test_ok" if max_frames is not None else "ok"
        error = ""
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        print(f"FAILED: {video_path.name}: {error}")
    finally:
        if progress_bar is not None:
            progress_bar.close()
        if container is not None:
            container.close()

    runtime = time.perf_counter() - start_time
    processing_fps = decoded_frames / runtime if runtime > 0 else 0.0
    return VideoSummary(
        source_path=str(video_path.resolve()),
        video_name=video_path.name,
        input_width=input_width,
        input_height=input_height,
        inference_width=resize_width,
        inference_height=resize_height,
        fps_used=round(fps, 9),
        time_base=str(time_base or ""),
        decoded_frames=decoded_frames,
        detection_rows=detection_rows,
        first_pts="" if first_pts is None else str(first_pts),
        last_pts="" if last_pts is None else str(last_pts),
        last_time_sec_pts_raw="" if last_pts_time is None else f"{last_pts_time:.6f}",
        duplicate_pts_steps=duplicate_pts_steps,
        backward_pts_steps=backward_pts_steps,
        missing_pts_frames=missing_pts_frames,
        runtime_sec=round(runtime, 3),
        processing_fps=round(processing_fps, 3),
        status=status,
        output_csv=str(output_csv.resolve()),
        error=error,
    )


def extract_yolo(
    *,
    model: str | Path,
    input_dir: str | Path | None = None,
    video: str | Path | None = None,
    output_dir: str | Path | None = None,
    output_csv: str | Path | None = None,
    summary_csv: str | Path | None = None,
    mode: str = "track",
    tracker_type: str = "bytetrack",
    track_buffer: int = 120,
    with_reid: bool = False,
    gmc_method: str = "none",
    conf: float = 0.25,
    imgsz: int = 640,
    device: str = "auto",
    half: bool = False,
    classes: Optional[Sequence[int]] = None,
    chunk_size: int = 10_000,
    resize_width: int = 1280,
    resize_height: int = 720,
    fallback_fps: float = 30.0,
    max_frames: Optional[int] = None,
    skip_existing: bool = True,
    overwrite: bool = False,
    progress: bool = True,
) -> list[VideoSummary]:
    """Extract one detection CSV per video and return per-video summaries."""
    if (input_dir is None) == (video is None):
        raise ValueError("Provide exactly one of input_dir or video")
    if resize_width < 1 or resize_height < 1:
        raise ValueError("resize_width and resize_height must be positive")
    if fallback_fps <= 0:
        raise ValueError("fallback_fps must be positive")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if mode not in {"track", "detect"}:
        raise ValueError("mode must be 'track' or 'detect'")

    av, cv2, torch, YOLO = import_dependencies()
    del av, cv2
    selected_device = resolve_device(device, torch)
    model_path = Path(model).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if input_dir is not None:
        input_root = Path(input_dir).expanduser().resolve()
        if not input_root.is_dir():
            raise NotADirectoryError(f"Input directory not found: {input_root}")
        if output_dir is None:
            raise ValueError("output_dir is required when input_dir is used")
        output_root = Path(output_dir).expanduser().resolve()
        jobs = [
            (path, detection_output_path(path, input_root, output_root))
            for path in iter_videos(input_root)
        ]
        if not jobs:
            raise FileNotFoundError(f"No supported videos found under: {input_root}")
    else:
        video_path = Path(video).expanduser().resolve()  # type: ignore[arg-type]
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if output_csv is None:
            if output_dir is None:
                output_root = video_path.parent / "Detection_CSV"
            else:
                output_root = Path(output_dir).expanduser().resolve()
            output_path = output_root / f"{video_path.stem}_detections.csv"
        else:
            output_path = Path(output_csv).expanduser().resolve()
        jobs = [(video_path, output_path)]
        output_root = output_path.parent

    if summary_csv is None:
        summary_path = output_root / "summary.csv"
    else:
        summary_path = Path(summary_csv).expanduser().resolve()

    print(f"Loading model: {model_path}")
    print(f"Device: {selected_device}")
    print(f"Inference geometry: {resize_width}x{resize_height} full-frame stretch")
    print(f"Videos: {len(jobs)}")
    yolo_model = YOLO(str(model_path))
    tracker_yaml = make_tracker_yaml(
        tracker_type=tracker_type,
        track_buffer=track_buffer,
        with_reid=with_reid,
        gmc_method=gmc_method,
    )

    summaries: list[VideoSummary] = []
    try:
        for index, (video_path, output_path) in enumerate(jobs, start=1):
            print(f"\n[{index}/{len(jobs)}] {video_path}")
            summary = extract_video(
                model=yolo_model,
                video_path=video_path,
                output_csv=output_path,
                tracker_yaml=tracker_yaml,
                mode=mode,
                device=selected_device,
                conf=conf,
                imgsz=imgsz,
                half=half,
                classes=classes,
                chunk_size=chunk_size,
                resize_width=resize_width,
                resize_height=resize_height,
                fallback_fps=fallback_fps,
                max_frames=max_frames,
                skip_existing=skip_existing,
                overwrite=overwrite,
                progress=progress,
            )
            summaries.append(summary)
            write_summary_upsert(summary_path, summary)
            print(
                f"{summary.status}: {summary.decoded_frames} frames, "
                f"{summary.detection_rows} rows, {summary.runtime_sec:.1f}s"
            )
    finally:
        safe_remove(tracker_yaml)

    print(f"\nSummary: {summary_path}")
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--summary-csv", type=Path)
    parser.add_argument("--mode", choices=("track", "detect"), default="track")
    parser.add_argument("--tracker-type", choices=("bytetrack", "botsort"), default="bytetrack")
    parser.add_argument("--track-buffer", type=int, default=120)
    parser.add_argument("--with-reid", action="store_true")
    parser.add_argument("--gmc-method", default="none")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--classes", nargs="*", type=int)
    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument("--resize-width", type=int, default=1280)
    parser.add_argument("--resize-height", type=int, default=720)
    parser.add_argument("--fallback-fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    extract_yolo(
        model=args.model,
        input_dir=args.input_dir,
        video=args.video,
        output_dir=args.output_dir,
        output_csv=args.output_csv,
        summary_csv=args.summary_csv,
        mode=args.mode,
        tracker_type=args.tracker_type,
        track_buffer=args.track_buffer,
        with_reid=args.with_reid,
        gmc_method=args.gmc_method,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        classes=args.classes,
        chunk_size=args.chunk_size,
        resize_width=args.resize_width,
        resize_height=args.resize_height,
        fallback_fps=args.fallback_fps,
        max_frames=args.max_frames,
        skip_existing=not args.no_skip_existing,
        overwrite=args.overwrite,
        progress=not args.no_progress,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
