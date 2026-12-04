# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""
GUI-independent batch runner for image preprocessing.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .core import (
    apply_processing_pipeline_with_settings,
    gpu_preprocessing_available,
    normalize_processing_settings,
)
from .io import PlannedFrameTask, load_task_image, write_image, write_image_list_file


ProgressCallback = Callable[[str, int, int, str], None]


@dataclass
class BatchProcessingResult:
    """Summary of one batch preprocessing run."""

    output_dir: Path
    processed_count: int
    failed_count: int
    image_list_files: dict[int, Path]
    image_relpaths_by_camera: dict[int, list[str]]
    failures: list[str] = field(default_factory=list)
    gpu_fallback_count: int = 0


def _emit_progress(callback: ProgressCallback | None, stage: str, current: int, total: int, message: str) -> None:
    if callback is not None:
        callback(stage, current, total, message)


def _ensure_output_dirs(tasks: Sequence[PlannedFrameTask]) -> None:
    for task in tasks:
        task.output_path.parent.mkdir(parents=True, exist_ok=True)


def _process_single_task(
    task: PlannedFrameTask,
    task_index: int,
    normalized_settings: dict,
    backgrounds: dict[int, np.ndarray],
    gpu_backgrounds: dict[int, object] | None = None,
    use_gpu: bool = False,
) -> tuple[int, PlannedFrameTask, str | None, bool]:
    """
    Return the task, error information and whether GPU processing needed a CPU retry.
    """
    retried_on_cpu = False
    try:
        raw_img = load_task_image(task)
        bg = (
            gpu_backgrounds.get(task.cam_idx)
            if use_gpu and gpu_backgrounds is not None
            else backgrounds.get(task.cam_idx)
        )
        try:
            processed_img = apply_processing_pipeline_with_settings(
                raw_img,
                bg,
                task.cam_idx,
                normalized_settings,
                use_gpu=use_gpu,
            )
        except Exception:
            if not use_gpu:
                raise
            retried_on_cpu = True
            # The CPU implementation is authoritative. A CUDA/runtime failure
            # retries the same frame there, so output pixels never depend on
            # GPU availability.
            processed_img = apply_processing_pipeline_with_settings(
                raw_img,
                backgrounds.get(task.cam_idx),
                task.cam_idx,
                normalized_settings,
                use_gpu=False,
            )

        ok = write_image(task.output_path, processed_img)
        if not ok:
            raise RuntimeError(f"Failed to write processed image: {task.output_path}")

        return (task_index, task, None, retried_on_cpu)
    except Exception as exc:
        return (task_index, task, str(exc), retried_on_cpu)


def run_batch_processing(
    tasks: Sequence[PlannedFrameTask],
    *,
    output_dir: str | Path,
    settings: Mapping,
    backgrounds: Mapping[int, np.ndarray] | None = None,
    progress_callback: ProgressCallback | None = None,
    continue_on_error: bool = True,
    workers: int = 1,
    cpu_only: bool = False,
) -> BatchProcessingResult:
    """
    Run preprocessing for planned TIFF/CINE tasks and write per-camera image lists.

    Args:
        tasks: Sequence of preprocessing tasks to execute.
        output_dir: Directory where processed TIFFs and image lists will be written.
        settings: Processing settings (background, invert, denoise, etc.).
        backgrounds: Optional per-camera background images for subtraction.
        progress_callback: Optional callback for progress updates.
        continue_on_error: If True, collect failures and continue; if False, raise on first failure.
        workers: Number of parallel workers (default=1 for sequential). Use 0 to use all available CPU cores.
        cpu_only: Disable CUDA preprocessing and use the exact CPU pipeline only.

    Returns:
        BatchProcessingResult with processed counts, image lists, and failures.
    """
    normalized_settings = normalize_processing_settings(dict(settings))
    output_dir = Path(output_dir).expanduser().resolve()
    tasks = list(tasks)
    backgrounds = dict(backgrounds or {})

    use_gpu = False
    gpu_backgrounds: dict[int, object] | None = None
    if not cpu_only:
        available, detail = gpu_preprocessing_available()
        if available:
            try:
                import cupy as cp

                gpu_backgrounds = {
                    cam_idx: cp.asarray(background)
                    for cam_idx, background in backgrounds.items()
                }
                use_gpu = True
                _emit_progress(
                    progress_callback,
                    "mode",
                    0,
                    len(tasks),
                    f"GPU preprocessing: {detail}",
                )
            except Exception as exc:
                _emit_progress(
                    progress_callback,
                    "mode",
                    0,
                    len(tasks),
                    f"GPU unavailable; exact CPU fallback: {exc}",
                )
        else:
            _emit_progress(
                progress_callback,
                "mode",
                0,
                len(tasks),
                f"GPU unavailable; exact CPU fallback: {detail}",
            )
    else:
        _emit_progress(
            progress_callback, "mode", 0, len(tasks),
            "CPU-only preprocessing",
        )

    if workers < 0:
        raise ValueError("workers must be >= 0")
    if workers == 0:
        workers = max(1, int(os.cpu_count() or 1))

    if not tasks:
        return BatchProcessingResult(
            output_dir=output_dir,
            processed_count=0,
            failed_count=0,
            image_list_files={},
            image_relpaths_by_camera={},
            failures=[],
        )

    _ensure_output_dirs(tasks)

    image_relpaths_by_camera: dict[int, list[str]] = defaultdict(list)
    failures: list[str] = []
    processed_count = 0
    failed_count = 0
    gpu_fallback_count = 0
    total = len(tasks)

    # Track results by original task index to preserve order
    results_by_index: dict[int, tuple[PlannedFrameTask, str | None]] = {}

    if workers <= 1:
        # Sequential processing (original behavior)
        for current, task in enumerate(tasks, start=1):
            task_index, task, error, retried_on_cpu = _process_single_task(
                task, current - 1, normalized_settings, backgrounds,
                gpu_backgrounds, use_gpu,
            )
            results_by_index[task_index] = (task, error)
            gpu_fallback_count += int(retried_on_cpu)

            if error is None:
                processed_count += 1
                _emit_progress(progress_callback, "process", current, total, f"Processed {current}/{total}: {task.output_relpath}")
            else:
                failed_count += 1
                failures.append(f"{task.output_relpath}: {error}")
                _emit_progress(progress_callback, "process", current, total, f"Failed {current}/{total}: {task.output_relpath}")
                if not continue_on_error:
                    raise RuntimeError(f"{task.output_relpath}: {error}")
    else:
        # Parallel processing with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Submit all tasks
            future_to_index = {
                executor.submit(
                    _process_single_task,
                    task,
                    idx,
                    normalized_settings,
                    backgrounds,
                    gpu_backgrounds,
                    use_gpu,
                ): idx
                for idx, task in enumerate(tasks)
            }

            # Collect results as they complete
            completed = 0
            for future in as_completed(future_to_index):
                task_index, task, error, retried_on_cpu = future.result()
                results_by_index[task_index] = (task, error)
                gpu_fallback_count += int(retried_on_cpu)
                completed += 1

                if error is None:
                    processed_count += 1
                    _emit_progress(progress_callback, "process", completed, total, f"Processed {completed}/{total}: {task.output_relpath}")
                else:
                    failed_count += 1
                    failures.append(f"{task.output_relpath}: {error}")
                    _emit_progress(progress_callback, "process", completed, total, f"Failed {completed}/{total}: {task.output_relpath}")
                    if not continue_on_error:
                        # Cancel remaining tasks
                        for f in future_to_index:
                            f.cancel()
                        raise RuntimeError(f"{task.output_relpath}: {error}")

    # Reconstruct image lists in original task order
    for task_index in sorted(results_by_index.keys()):
        task, error = results_by_index[task_index]
        if error is None:
            image_relpaths_by_camera[task.cam_idx].append(task.output_relpath)

    image_list_files: dict[int, Path] = {}
    cameras = sorted(image_relpaths_by_camera)
    list_total = len(cameras)
    for current, cam_idx in enumerate(cameras, start=1):
        image_list_path = output_dir / f"cam{cam_idx}ImageNames.txt"
        image_list_files[cam_idx] = write_image_list_file(image_list_path, image_relpaths_by_camera[cam_idx])
        _emit_progress(progress_callback, "write_lists", current, list_total, f"Wrote image list for cam{cam_idx}")

    if gpu_fallback_count:
        _emit_progress(progress_callback, "mode", total, total,
                       f"GPU preprocessing retried {gpu_fallback_count} frame(s) on CPU")
    return BatchProcessingResult(
        output_dir=output_dir,
        processed_count=processed_count,
        failed_count=failed_count,
        image_list_files=image_list_files,
        image_relpaths_by_camera={cam_idx: list(paths) for cam_idx, paths in image_relpaths_by_camera.items()},
        failures=failures,
        gpu_fallback_count=gpu_fallback_count,
    )
