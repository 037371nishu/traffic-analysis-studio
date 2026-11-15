"""Stage 1 desktop adaptation of Crash_Analysis_commented_batch: detection, tracking, type votes.

The notebook's downstream track cleaning, turns, speeds, and exports are NOT yet included.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import math
import time

import cv2
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / 'models'
OUTPUT_DIR = PROJECT_DIR / 'outputs'
DETECT_MODEL = MODEL_DIR / 'yolov8s.pt'
TYPE_MODEL = MODEL_DIR / 'vehicle_types_team_v3.pt'
COCO_VEHICLES = {2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}
EXCLUDE = {'Road Signs', 'Sign board', 'Traffic light'}


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def run_detection_test(video_path, seconds=10, progress=None):
    """Process first seconds of video and save raw tracks + diagnostic video.

    progress: optional callable(percent: int). Call from a worker thread, not the GUI thread.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f'Video not found: {video_path}')
    for path in (DETECT_MODEL, TYPE_MODEL):
        if not path.is_file():
            raise FileNotFoundError(f'Model not found: {path}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    output_stem = f'{stem}_stage1'
    csv_path = OUTPUT_DIR / f'{output_stem}_raw_tracks.csv'
    summary_path = OUTPUT_DIR / f'{output_stem}_summary.json'
    video_out = OUTPUT_DIR / f'{output_stem}_annotated.mp4'
    tracker_path = OUTPUT_DIR / 'bytetrack_custom.yaml'
    tracker_path.write_text(
        'tracker_type: bytetrack\n'
        'track_high_thresh: 0.25\n'
        'track_low_thresh: 0.1\n'
        'new_track_thresh: 0.3\n'
        'track_buffer: 75\n'
        'match_thresh: 0.8\n'
        'fuse_score: True\n', encoding='utf-8'
    )
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    detector = YOLO(str(DETECT_MODEL))
    type_model = YOLO(str(TYPE_MODEL))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')
    writer = None
    rows = []
    detect_votes = defaultdict(Counter)
    type_votes = defaultdict(Counter)
    type_hits = Counter()
    processed = 0
    begin = time.monotonic()
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target = max(1, int(seconds * fps))
        if frame_count > 0:
            target = min(target, frame_count)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            raise RuntimeError('Cannot read video dimensions')
        writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('Cannot create output MP4 (check OpenCV video codec support)')
        for frame_index in range(target):
            ok, frame = cap.read()
            if not ok:
                break
            result = detector.track(
                frame, persist=True, tracker=str(tracker_path),
                conf=0.25, classes=list(COCO_VEHICLES), imgsz=960,
                verbose=False, device=device,
            )[0]
            typed_boxes = []
            if processed % 3 == 0:
                tr = type_model.predict(frame, conf=0.25, imgsz=960, verbose=False, device=device)[0]
                for box, cls, confidence in zip(tr.boxes.xyxy.tolist(), tr.boxes.cls.int().tolist(), tr.boxes.conf.tolist()):
                    name = type_model.names[int(cls)]
                    if name not in EXCLUDE:
                        typed_boxes.append((box, name, confidence))
            annotated = frame.copy()
            if result.boxes is not None and result.boxes.id is not None:
                for tid, cls, confidence, box in zip(
                    result.boxes.id.int().tolist(),
                    result.boxes.cls.int().tolist(),
                    result.boxes.conf.tolist(),
                    result.boxes.xyxy.tolist(),
                ):
                    x1, y1, x2, y2 = box
                    if y2 - y1 > 1.6 * max(1.0, x2 - x1):
                        continue
                    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    detect_votes[tid][COCO_VEHICLES[cls]] += confidence * area
                    if typed_boxes:
                        best = max(typed_boxes, key=lambda item: box_iou(box, item[0]))
                        if box_iou(box, best[0]) >= 0.40:
                            type_votes[tid][best[1]] += best[2] * area
                            type_hits[tid] += 1
                    rows.append([frame_index, round(frame_index / fps, 4), tid, round(confidence, 4),
                                 round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
                    best_type = (type_votes[tid].most_common(1)[0][0]
                                 if type_hits[tid] >= 3 and type_votes[tid]
                                 else COCO_VEHICLES[cls])
                    p1 = (int(x1), int(y1))
                    p2 = (int(x2), int(y2))
                    cv2.rectangle(annotated, p1, p2, (40, 200, 255), 2)
                    cv2.putText(annotated, f'ID {tid}: {best_type}',
                                (p1[0], max(20, p1[1] - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 200, 255), 2)
            writer.write(annotated)
            processed += 1
            if progress:
                progress(round(100 * processed / target))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        out = csv.writer(f)
        out.writerow(['frame', 'time_s', 'track_id', 'conf', 'x1', 'y1', 'x2', 'y2'])
        out.writerows(rows)
    summary = {'video': video_path.name, 'device': device, 'fps': fps,
               'frames_processed': processed, 'tracking_ids_seen': len(detect_votes),
               'elapsed_seconds': round(time.monotonic() - begin, 1),
               'note': 'IDs are raw; not cleaned/stitched into unique vehicles',
               'class_votes': {
                   str(tid): {
                       'detector': dict(detect_votes[tid]),
                       'custom': dict(type_votes[tid]),
                       'custom_hits': type_hits[tid],
                   } for tid in detect_votes
               }}
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return {'csv': str(csv_path), 'video': str(video_out), 'summary': str(summary_path), **{k: summary[k] for k in ('device', 'frames_processed', 'tracking_ids_seen', 'elapsed_seconds')}}
