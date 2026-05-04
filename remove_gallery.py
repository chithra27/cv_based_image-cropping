from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif", ".jpng"}
cv2 = None


def require_opencv() -> None:
    global cv2

    if cv2 is not None:
        return

    try:
        import cv2 as loaded_cv2
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: opencv-python. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    cv2 = loaded_cv2


@dataclass(frozen=True)
class DetectionConfig:
    detection_threshold: float = 0.13
    dark_pixel_threshold: int = 88
    canny_low: int = 45
    canny_high: int = 145

    # Shared-content rectangle detection.
    min_content_area_ratio: float = 0.28
    max_content_area_ratio: float = 0.98
    min_rectangularity: float = 0.58
    min_rectangle_score: float = 0.62
    border_padding: int = 2

    # Side UI detection for galleries, participant panels, and Teams controls.
    max_side_scan_ratio: float = 0.42
    min_side_crop_ratio: float = 0.035
    side_margin_px: int = 4
    boundary_threshold_ratio: float = 0.42

    # Teams black-canvas detection. This is the preferred detector for recordings
    # where the shared desktop is surrounded by black Teams background.
    background_dark_threshold: int = 18
    active_projection_ratio: float = 0.12
    dense_content_projection_ratio: float = 0.65
    min_shared_area_ratio: float = 0.25
    row_merge_gap_ratio: float = 0.045
    column_merge_gap_ratio: float = 0.018
    edge_touch_tolerance_px: int = 8
    skip_no_shared: bool = True

    # Output safety.
    min_final_area_ratio: float = 0.25
    debug: bool = False

    # Deep Content Cropping
    enable_deep_crop: bool = True
    inner_content_threshold: float = 0.45
    padding_px: int = 5

    def validate(self) -> None:
        if self.detection_threshold < 0:
            raise ValueError("detection_threshold must be zero or greater")
        if not 0 <= self.dark_pixel_threshold <= 255:
            raise ValueError("dark_pixel_threshold must be between 0 and 255")
        if self.canny_low < 0 or self.canny_high < 0 or self.canny_low >= self.canny_high:
            raise ValueError("Canny thresholds must be non-negative and canny_low must be lower than canny_high")
        if not 0.05 <= self.min_content_area_ratio <= 0.95:
            raise ValueError("min_content_area_ratio must be between 0.05 and 0.95")
        if not self.min_content_area_ratio < self.max_content_area_ratio <= 1.0:
            raise ValueError("max_content_area_ratio must be greater than min_content_area_ratio and at most 1.0")
        if not 0.05 <= self.max_side_scan_ratio <= 0.60:
            raise ValueError("max_side_scan_ratio must be between 0.05 and 0.60")
        if not 0.01 <= self.min_side_crop_ratio <= 0.20:
            raise ValueError("min_side_crop_ratio must be between 0.01 and 0.20")
        if not 0 <= self.background_dark_threshold <= 255:
            raise ValueError("background_dark_threshold must be between 0 and 255")
        if not 0.01 <= self.active_projection_ratio <= 0.50:
            raise ValueError("active_projection_ratio must be between 0.01 and 0.50")
        if not 0.10 <= self.dense_content_projection_ratio <= 0.95:
            raise ValueError("dense_content_projection_ratio must be between 0.10 and 0.95")


@dataclass(frozen=True)
class CropResult:
    crop_box: tuple[int, int, int, int]
    method: str
    detected_sides: tuple[str, ...]
    side_insets: dict[str, int]
    rectangle_score: float
    side_scores: dict[str, float]
    elapsed_ms: float
    write_output: bool = True


def load_config(path: Path | None, args: argparse.Namespace) -> DetectionConfig:
    values = asdict(DetectionConfig())

    if path is not None:
        with path.open("r", encoding="utf-8") as config_file:
            loaded = json.load(config_file)
        unknown = sorted(set(loaded) - set(values))
        if unknown:
            raise ValueError(f"Unknown config key(s): {', '.join(unknown)}")
        values.update(loaded)

    if args.threshold is not None:
        values["detection_threshold"] = args.threshold
    if args.debug:
        values["debug"] = True

    config = DetectionConfig(**values)
    config.validate()
    return config


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def preprocess_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    normalized = clahe.apply(gray)
    return cv2.GaussianBlur(normalized, (3, 3), 0)


def make_edges(gray: np.ndarray, config: DetectionConfig) -> np.ndarray:
    edges = cv2.Canny(gray, config.canny_low, config.canny_high)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(edges, kernel, iterations=1)


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def trim_auto_margins(image: np.ndarray, threshold: int = 240) -> tuple[int, int, int, int]:
    """Find the bounding box of non-uniform margins (e.g., white or black bars)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect dark margins
    _, dark_thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    # Detect light margins
    _, light_thresh = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY_INV)
    
    combined = cv2.bitwise_and(dark_thresh, light_thresh)
    coords = cv2.findNonZero(combined)
    
    if coords is None:
        return 0, 0, image.shape[1], image.shape[0]
        
    x, y, w, h = cv2.boundingRect(coords)
    return x, y, x + w, y + h


def rectangle_centrality(box: tuple[int, int, int, int], width: int, height: int) -> float:
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    distance_x = abs(center_x - (width / 2)) / (width / 2)
    distance_y = abs(center_y - (height / 2)) / (height / 2)
    return 1.0 - min(1.0, (distance_x + distance_y) / 2)


def touches_full_frame(box: tuple[int, int, int, int], width: int, height: int) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= 2 and y1 <= 2 and x2 >= width - 2 and y2 >= height - 2


def score_content_rectangle(
    contour: np.ndarray,
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    config: DetectionConfig,
) -> float:
    x1, y1, x2, y2 = box
    box_area = (x2 - x1) * (y2 - y1)
    image_area = width * height
    area_ratio = box_area / image_area

    if area_ratio < config.min_content_area_ratio or area_ratio > config.max_content_area_ratio:
        return 0.0
    if touches_full_frame(box, width, height):
        return 0.0

    contour_area = max(float(cv2.contourArea(contour)), 1.0)
    rectangularity = min(1.0, contour_area / max(float(box_area), 1.0))
    if rectangularity < config.min_rectangularity:
        return 0.0

    centrality = rectangle_centrality(box, width, height)
    border_clearance = min(x1, y1, width - x2, height - y2)
    inset_bonus = min(1.0, max(0, border_clearance) / max(20, min(width, height) * 0.03))

    return (0.48 * area_ratio) + (0.25 * rectangularity) + (0.20 * centrality) + (0.07 * inset_bonus)


def detect_shared_content_rectangle(
    image: np.ndarray,
    gray: np.ndarray,
    config: DetectionConfig,
) -> tuple[tuple[int, int, int, int] | None, float]:
    height, width = gray.shape
    edges = make_edges(gray, config)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_score = 0.0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * 0.25 or h < height * 0.25:
            continue

        box = clamp_box(
            (
                x + config.border_padding,
                y + config.border_padding,
                x + w - config.border_padding,
                y + h - config.border_padding,
            ),
            width,
            height,
        )
        score = score_content_rectangle(contour, box, width, height, config)
        if score > best_score:
            best_box = box
            best_score = score

    if best_box is not None and best_score >= config.min_rectangle_score:
        return best_box, best_score

    return None, best_score


def detect_inner_content_box(
    image: np.ndarray,
    config: DetectionConfig,
) -> tuple[int, int, int, int] | None:
    """Perform a second pass to find the tightest content rectangle within a cleaned image."""
    height, width = image.shape[:2]
    gray = preprocess_gray(image)
    edges = make_edges(gray, config)
    
    # Close small gaps to find solid content blocks
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_inner_box = None
    max_area = 0
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        area_ratio = area / (width * height)
        
        # We look for a large central rectangle that is not the full frame
        if area_ratio > 0.40 and area_ratio < 0.99:
            if area > max_area:
                # Add some padding back
                best_inner_box = clamp_box(
                    (
                        x - config.padding_px,
                        y - config.padding_px,
                        x + w + config.padding_px,
                        y + h + config.padding_px,
                    ),
                    width,
                    height,
                )
                max_area = area
                
    return best_inner_box


def find_runs(active: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None

    for index, value in enumerate(active):
        if value and start is None:
            start = index
        if (not value or index == active.size - 1) and start is not None:
            end = index if not value else index + 1
            runs.append((start, end))
            start = None

    return runs


def merge_close_runs(runs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    if not runs:
        return []

    merged = [runs[0]]
    for start, end in runs[1:]:
        previous_start, previous_end = merged[-1]
        if start - previous_end <= max_gap:
            merged[-1] = (previous_start, end)
        else:
            merged.append((start, end))

    return merged


def choose_longest_run(runs: list[tuple[int, int]], min_length: int) -> tuple[int, int] | None:
    candidates = [(start, end) for start, end in runs if end - start >= min_length]
    if not candidates:
        return None

    return max(candidates, key=lambda run: run[1] - run[0])


def detect_shared_screen_from_black_canvas(
    image: np.ndarray,
    config: DetectionConfig,
) -> tuple[tuple[int, int, int, int] | None, float, bool]:
    """Find the shared desktop rectangle surrounded by black Teams canvas."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    non_background = gray > config.background_dark_threshold

    bright_ratio = float(np.mean(gray > 80))
    if np.mean(non_background) < 0.04:
        return None, 0.0, True

    column_active = np.mean(non_background, axis=0) > config.active_projection_ratio
    row_active = np.mean(non_background, axis=1) > config.active_projection_ratio

    column_runs = merge_close_runs(
        find_runs(column_active),
        max(2, int(width * config.column_merge_gap_ratio)),
    )
    row_runs = merge_close_runs(
        find_runs(row_active),
        max(2, int(height * config.row_merge_gap_ratio)),
    )

    column_run = choose_longest_run(column_runs, int(width * 0.25))
    row_run = choose_longest_run(row_runs, int(height * 0.20))

    if column_run is None or row_run is None:
        return None, 0.0, True

    x1, x2 = column_run
    dense_row_active = (
        np.mean(non_background[:, x1:x2], axis=1) > config.dense_content_projection_ratio
    )
    dense_row_runs = merge_close_runs(
        find_runs(dense_row_active),
        max(2, int(height * config.row_merge_gap_ratio)),
    )
    dense_row_run = choose_longest_run(dense_row_runs, int(height * 0.20))
    if dense_row_run is not None:
        row_run = dense_row_run

    y1, y2 = row_run
    box = clamp_box((x1, y1, x2, y2), width, height)
    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / (width * height)

    if area_ratio < config.min_shared_area_ratio:
        return None, area_ratio, True

    is_full_frame = touches_full_frame(box, width, height)
    if is_full_frame and gray.mean() < 80 and bright_ratio < 0.10:
        return None, area_ratio, True

    score = min(1.0, area_ratio + (bright_ratio * 0.35))
    return box, score, False


def smooth_profile(profile: np.ndarray, window: int) -> np.ndarray:
    if profile.size == 0:
        return profile
    window = max(3, min(window, profile.size))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(profile, kernel, mode="same")


def side_crop(gray: np.ndarray, side: str, amount: int) -> np.ndarray:
    height, width = gray.shape
    if side == "left":
        return gray[:, :amount]
    if side == "right":
        return gray[:, width - amount:]
    if side == "top":
        return gray[:amount, :]
    if side == "bottom":
        return gray[height - amount:, :]
    raise ValueError(f"Unsupported side: {side}")


def side_ui_score(gray: np.ndarray, edges: np.ndarray, side: str, amount: int, config: DetectionConfig) -> float:
    crop = side_crop(gray, side, amount)
    edge_crop = side_crop(edges, side, amount)

    if crop.size == 0:
        return 0.0

    edge_density = float(np.count_nonzero(edge_crop) / edge_crop.size)
    darkness = float(np.mean(crop < config.dark_pixel_threshold))
    brightness_uniformity = 1.0 - min(1.0, float(np.std(crop)) / 90.0)

    return (0.48 * edge_density) + (0.38 * darkness) + (0.14 * brightness_uniformity)


def profile_for_side(gray: np.ndarray, edges: np.ndarray, side: str, scan_px: int, config: DetectionConfig) -> np.ndarray:
    height, width = gray.shape

    if side == "left":
        dark = np.mean(gray[:, :scan_px] < config.dark_pixel_threshold, axis=0)
        edge = np.mean(edges[:, :scan_px] > 0, axis=0)
    elif side == "right":
        dark = np.mean(gray[:, width - scan_px:] < config.dark_pixel_threshold, axis=0)[::-1]
        edge = np.mean(edges[:, width - scan_px:] > 0, axis=0)[::-1]
    elif side == "top":
        dark = np.mean(gray[:scan_px, :] < config.dark_pixel_threshold, axis=1)
        edge = np.mean(edges[:scan_px, :] > 0, axis=1)
    elif side == "bottom":
        dark = np.mean(gray[height - scan_px:, :] < config.dark_pixel_threshold, axis=1)[::-1]
        edge = np.mean(edges[height - scan_px:, :] > 0, axis=1)[::-1]
    else:
        raise ValueError(f"Unsupported side: {side}")

    if np.max(edge) > 0:
        edge = edge / np.max(edge)

    return smooth_profile((0.62 * dark) + (0.38 * edge), max(7, scan_px // 35))


def estimate_side_boundary(
    gray: np.ndarray,
    edges: np.ndarray,
    side: str,
    config: DetectionConfig,
) -> tuple[int, float]:
    height, width = gray.shape
    axis_length = width if side in {"left", "right"} else height
    scan_px = max(8, int(axis_length * config.max_side_scan_ratio))
    min_crop_px = max(6, int(axis_length * config.min_side_crop_ratio))

    score = side_ui_score(gray, edges, side, scan_px, config)
    if score < config.detection_threshold:
        return 0, score

    profile = profile_for_side(gray, edges, side, scan_px, config)
    low = float(np.percentile(profile, 25))
    high = float(np.percentile(profile, 88))
    threshold = low + ((high - low) * config.boundary_threshold_ratio)

    active = np.where(profile >= threshold)[0]
    if active.size == 0:
        return 0, score

    # Use the continuous UI-heavy region closest to the image edge.
    if active[0] > max(4, min_crop_px // 2):
        return 0, score

    boundary = int(active[0])
    for index in active[1:]:
        if index - boundary > max(4, scan_px // 80):
            break
        boundary = int(index)

    boundary += 1 + config.side_margin_px
    if boundary < min_crop_px:
        return 0, score

    return min(boundary, scan_px), score


def detect_side_insets(gray: np.ndarray, config: DetectionConfig) -> tuple[dict[str, int], dict[str, float]]:
    edges = make_edges(gray, config)
    insets: dict[str, int] = {}
    scores: dict[str, float] = {}

    for side in ("left", "right", "top", "bottom"):
        boundary, score = estimate_side_boundary(gray, edges, side, config)
        scores[side] = score
        if boundary > 0:
            insets[side] = boundary

    return insets, scores


def box_from_insets(width: int, height: int, insets: dict[str, int]) -> tuple[int, int, int, int]:
    return clamp_box(
        (
            insets.get("left", 0),
            insets.get("top", 0),
            width - insets.get("right", 0),
            height - insets.get("bottom", 0),
        ),
        width,
        height,
    )


def valid_final_box(box: tuple[int, int, int, int], width: int, height: int, config: DetectionConfig) -> bool:
    x1, y1, x2, y2 = box
    area_ratio = ((x2 - x1) * (y2 - y1)) / (width * height)
    return area_ratio >= config.min_final_area_ratio


def apply_insets_to_box(
    box: tuple[int, int, int, int],
    insets: dict[str, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Remove detected Teams UI bands even when a content rectangle was found."""
    x1, y1, x2, y2 = box

    x1 = max(x1, insets.get("left", 0))
    y1 = max(y1, insets.get("top", 0))
    x2 = min(x2, width - insets.get("right", 0))
    y2 = min(y2, height - insets.get("bottom", 0))

    return clamp_box((x1, y1, x2, y2), width, height)


def insets_for_edges_still_on_canvas(
    box: tuple[int, int, int, int],
    insets: dict[str, int],
    width: int,
    height: int,
    config: DetectionConfig,
) -> dict[str, int]:
    x1, y1, x2, y2 = box
    tolerance = config.edge_touch_tolerance_px
    selected: dict[str, int] = {}

    if y1 <= tolerance and "top" in insets:
        selected["top"] = insets["top"]
    if y2 >= height - tolerance and "bottom" in insets:
        selected["bottom"] = insets["bottom"]

    return selected


def choose_crop_box(image: np.ndarray, config: DetectionConfig) -> CropResult:
    started = time.perf_counter()
    height, width = image.shape[:2]
    gray = preprocess_gray(image)

    canvas_box, canvas_score, no_shared_screen = detect_shared_screen_from_black_canvas(image, config)
    rectangle_box, rectangle_score = detect_shared_content_rectangle(image, gray, config)
    insets, side_scores = detect_side_insets(gray, config)
    inset_box = box_from_insets(width, height, insets)

    if canvas_box and valid_final_box(canvas_box, width, height, config):
        selected_insets = insets_for_edges_still_on_canvas(canvas_box, insets, width, height, config)
        combined_box = apply_insets_to_box(canvas_box, selected_insets, width, height)
        if selected_insets and valid_final_box(combined_box, width, height, config):
            crop_box = combined_box
            method = "teams-canvas+side-ui-insets"
        else:
            crop_box = canvas_box
            method = "teams-canvas"
        insets = selected_insets
        rectangle_score = max(rectangle_score, canvas_score)
    elif no_shared_screen and config.skip_no_shared:
        crop_box = (0, 0, width, height)
        method = "no-shared-screen"
    elif rectangle_box and valid_final_box(rectangle_box, width, height, config):
        combined_box = apply_insets_to_box(rectangle_box, insets, width, height)
        if insets and valid_final_box(combined_box, width, height, config):
            crop_box = combined_box
            method = "shared-content-rectangle+side-ui-insets"
        else:
            crop_box = rectangle_box
            method = "shared-content-rectangle"
    elif insets and valid_final_box(inset_box, width, height, config):
        crop_box = inset_box
        method = "side-ui-insets"
    else:
        crop_box = (0, 0, width, height)
        method = "no-safe-crop"

    # --- Deep Content Cropping Pass ---
    if config.enable_deep_crop and method not in ("no-shared-screen", "no-safe-crop"):
        x1, y1, x2, y2 = crop_box
        sub_image = image[y1:y2, x1:x2]
        
        if sub_image.size > 0:
            # 1. Trim margins (white/black bars)
            m_x1, m_y1, m_x2, m_y2 = trim_auto_margins(sub_image)
            
            # 2. Detect inner content box within the trimmed sub-image
            trimmed_sub = sub_image[m_y1:m_y2, m_x1:m_x2]
            inner_box = detect_inner_content_box(trimmed_sub, config)
            
            if inner_box:
                ix1, iy1, ix2, iy2 = inner_box
                # Map back to global coordinates
                final_x1 = x1 + m_x1 + ix1
                final_y1 = y1 + m_y1 + iy1
                final_x2 = x1 + m_x1 + ix2
                final_y2 = y1 + m_y1 + iy2
                
                crop_box = clamp_box((final_x1, final_y1, final_x2, final_y2), width, height)
                method += "+deep-crop"
            elif (m_x2 - m_x1) < sub_image.shape[1] or (m_y2 - m_y1) < sub_image.shape[0]:
                # If only margins were found but no specific inner box
                crop_box = clamp_box((x1 + m_x1, y1 + m_y1, x1 + m_x2, y1 + m_y2), width, height)
                method += "+margin-trim"

    elapsed_ms = (time.perf_counter() - started) * 1000
    return CropResult(
        crop_box=crop_box,
        method=method,
        detected_sides=tuple(sorted(insets)),
        side_insets=insets,
        rectangle_score=rectangle_score,
        side_scores=side_scores,
        elapsed_ms=elapsed_ms,
        write_output=method != "no-shared-screen",
    )


def draw_debug(image: np.ndarray, result: CropResult) -> np.ndarray:
    debug_image = image.copy()
    x1, y1, x2, y2 = result.crop_box

    cv2.rectangle(debug_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(
        debug_image,
        f"{result.method} score={result.rectangle_score:.3f}",
        (max(10, x1 + 8), max(30, y1 + 30)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )

    y = 32
    for side, score in result.side_scores.items():
        inset = result.side_insets.get(side, 0)
        cv2.putText(
            debug_image,
            f"{side}: {score:.3f} inset={inset}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        y += 28

    return debug_image


def process_screenshot(input_path: Path, output_path: Path, config: DetectionConfig) -> CropResult:
    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError("Could not read image")

    result = choose_crop_box(image, config)
    x1, y1, x2, y2 = result.crop_box
    cleaned_image = image[y1:y2, x1:x2]

    same_file = input_path.resolve() == output_path.resolve()
    if not result.write_output:
        if same_file:
            return result
        if output_path.exists():
            output_path.unlink()
        return result

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_path = output_path
    if same_file:
        write_path = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")

    if not cv2.imwrite(str(write_path), cleaned_image):
        raise ValueError(f"Could not write output image: {output_path}")

    if same_file:
        write_path.replace(output_path)

    return result


def iter_images(input_folder: Path) -> Iterable[Path]:
    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")

    for path in sorted(input_folder.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            yield path


def process_folder(
    input_folder: Path,
    output_folder: Path,
    config: DetectionConfig,
    metrics_path: Path,
) -> int:
    require_opencv()
    processed = 0

    if input_folder.exists():
        for path in list(input_folder.iterdir()):
            if path.is_file() and path.suffix.lower() == ".pdf":
                try:
                    import fitz
                except ImportError:
                    logging.error("PyMuPDF is required to process PDFs. Skipping %s", path.name)
                    continue
                logging.info("Extracting images from PDF: %s", path.name)
                try:
                    doc = fitz.open(str(path))
                    for i, page in enumerate(doc):
                        pix = page.get_pixmap()
                        image_path = path.with_name(f"{path.stem}_page_{i+1}.png")
                        pix.save(str(image_path))
                    doc.close()
                    path.unlink()
                except Exception as e:
                    logging.error("Failed to extract PDF %s: %s", path.name, e)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=[
                "file_name",
                "status",
                "method",
                "crop_box",
                "detected_sides",
                "side_insets",
                "rectangle_score",
                "left_score",
                "right_score",
                "top_score",
                "bottom_score",
                "elapsed_ms",
                "error",
            ],
        )
        writer.writeheader()

        for input_path in iter_images(input_folder):
            output_path = output_folder / input_path.name
            try:
                result = process_screenshot(input_path, output_path, config)
                side_text = ",".join(result.detected_sides) if result.detected_sides else "none"
                rounded_scores = {side: round(score, 4) for side, score in result.side_scores.items()}
                logging.info(
                    "%s method=%s crop=%s sides=%s rectangle_score=%.4f side_scores=%s elapsed_ms=%.1f",
                    input_path.name,
                    result.method,
                    result.crop_box,
                    side_text,
                    result.rectangle_score,
                    rounded_scores,
                    result.elapsed_ms,
                )
                writer.writerow(
                    {
                        "file_name": input_path.name,
                        "status": "ok" if result.write_output else "skipped",
                        "method": result.method,
                        "crop_box": result.crop_box,
                        "detected_sides": side_text,
                        "side_insets": result.side_insets,
                        "rectangle_score": round(result.rectangle_score, 4),
                        "left_score": rounded_scores.get("left", 0),
                        "right_score": rounded_scores.get("right", 0),
                        "top_score": rounded_scores.get("top", 0),
                        "bottom_score": rounded_scores.get("bottom", 0),
                        "elapsed_ms": round(result.elapsed_ms, 1),
                        "error": "",
                    }
                )
                processed += 1
            except Exception as exc:
                logging.error("%s failed: %s", input_path.name, exc)
                writer.writerow(
                    {
                        "file_name": input_path.name,
                        "status": "failed",
                        "method": "",
                        "crop_box": "",
                        "detected_sides": "",
                        "side_insets": "",
                        "rectangle_score": "",
                        "left_score": "",
                        "right_score": "",
                        "top_score": "",
                        "bottom_score": "",
                        "elapsed_ms": "",
                        "error": str(exc),
                    }
                )

    if processed == 0:
        logging.warning("No supported images found in %s", input_folder)

    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop Microsoft Teams screenshots down to the shared-screen content rectangle."
    )
    parser.add_argument("--input", default="input", type=Path, help="Folder containing screenshots.")
    parser.add_argument("--output", default="output", type=Path, help="Base folder for cleaned screenshots. Subfolders will be created per run.")
    parser.add_argument("--url", type=str, help="Download an image or PDF from a URL and process it.")
    parser.add_argument("--config", type=Path, help="Optional JSON config file.")
    parser.add_argument("--log", default=Path("logs") / "processing.log", type=Path, help="Processing log path.")
    parser.add_argument("--metrics", default=Path("logs") / "metrics.csv", type=Path, help="CSV metrics output path.")
    parser.add_argument("--threshold", type=float, help="Override detection_threshold from config.")
    parser.add_argument("--debug", action="store_true", help="Deprecated. Debug images are not written to output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config, args)
    setup_logging(args.log)

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_output_folder = args.output / timestamp

    if args.url:
        try:
            import requests
        except ImportError as exc:
            raise SystemExit("Missing dependency: requests. Install with: pip install requests") from exc
        
        args.input.mkdir(parents=True, exist_ok=True)
        try:
            logging.info("Downloading from %s", args.url)
            response = requests.get(args.url)
            response.raise_for_status()
            
            from urllib.parse import urlparse
            filename = Path(urlparse(args.url).path).name
            if not filename or not any(filename.lower().endswith(ext) for ext in VALID_EXTENSIONS | {".pdf"}):
                content_type = response.headers.get('Content-Type', '')
                ext = ".jpg"
                if "png" in content_type: ext = ".png"
                elif "pdf" in content_type: ext = ".pdf"
                filename = f"downloaded_{int(time.time())}{ext}"
                
            download_path = args.input / filename
            download_path.write_bytes(response.content)
            logging.info("Saved downloaded file to %s", download_path)
        except Exception as e:
            logging.error("Failed to download URL %s: %s", args.url, e)
            return 1

    processed = process_folder(args.input, run_output_folder, config, args.metrics)
    logging.info("Completed batch. processed=%s", processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
