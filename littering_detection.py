"""
detection.py — GarbageGuard v2
================================
Improvements over v1:
  - Uses fine-tuned YOLOv8 weights (5 garbage classes instead of COCO proxies)
  - Throwing ACTION detection via trajectory analysis:
      * Tracks garbage object position across frames using IoU matching
      * Detects sudden appearance of garbage near a person (wasn't there → now is)
      * Detects fast-moving garbage with significant displacement
      * Links thrown object to nearest person via proximity check
  - Static garbage on the floor is IGNORED — only thrown/newly appeared objects fire

Dependencies:
    pip install ultralytics opencv-python-headless deep-sort-realtime numpy

Usage:
    python detection.py --source video.mp4 --model runs/garbage_detector/weights/best.pt --window
    python detection.py --source 0 --model runs/garbage_detector/weights/best.pt
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("detection")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DETECTION_CONF   = 0.40   # YOLO confidence threshold
TRACK_MAX_AGE    = 20     # frames to keep a DeepSORT track alive
COOLDOWN_SECONDS = 8      # min seconds between violations per person track ID

# Throwing detection thresholds
TRAJ_HISTORY     = 12     # position history frames per garbage object
MIN_DISPLACEMENT = 30     # px — minimum movement to be "thrown"
MIN_VELOCITY     = 8      # px/frame — minimum speed
NEW_OBJECT_FRAMES = 6     # frames — if object appeared within this window = "new"
PROXIMITY_PIXELS = 180    # max px from person to link them to the thrown object

SCREENSHOTS_DIR  = Path("violations")
CLIP_DIR         = SCREENSHOTS_DIR / "clips"
CLIP_PRE_SECONDS  = 5
CLIP_POST_SECONDS = 5
CLIP_JPEG_QUALITY = 80
CLIP_FPS_FALLBACK = 30.0
DEFAULT_SERVER_URL = os.getenv("VIOLATION_SERVER_URL", "http://127.0.0.1:8000")

# Must match the class names in your training data.yaml (in order)
GARBAGE_CLASSES  = ["bottle", "bag", "wrapper", "food_waste", "other_litter"]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GarbageTrack:
    """Tracks a single garbage object's position across frames."""
    obj_id: int
    class_name: str
    confidence: float
    positions: deque = field(default_factory=lambda: deque(maxlen=TRAJ_HISTORY))
    last_seen_frame: int = 0
    first_seen_frame: int = 0
    triggered: bool = False

    def update(self, cx: int, cy: int, frame_num: int, conf: float):
        self.positions.append((cx, cy, frame_num))
        self.last_seen_frame = frame_num
        self.confidence = max(self.confidence, conf)

    @property
    def velocity(self) -> tuple:
        if len(self.positions) < 2:
            return 0.0, 0.0
        recent = list(self.positions)[-4:]
        vx_list, vy_list = [], []
        for i in range(1, len(recent)):
            dt = max(1, recent[i][2] - recent[i-1][2])
            vx_list.append((recent[i][0] - recent[i-1][0]) / dt)
            vy_list.append((recent[i][1] - recent[i-1][1]) / dt)
        return float(np.mean(vx_list)), float(np.mean(vy_list))

    @property
    def speed(self) -> float:
        vx, vy = self.velocity
        return float(np.sqrt(vx**2 + vy**2))

    @property
    def total_displacement(self) -> float:
        if len(self.positions) < 2:
            return 0.0
        p0, p1 = self.positions[0], self.positions[-1]
        return float(np.sqrt((p1[0]-p0[0])**2 + (p1[1]-p0[1])**2))

    @property
    def center(self) -> tuple:
        if not self.positions:
            return (0, 0)
        return (self.positions[-1][0], self.positions[-1][1])


@dataclass
class Violation:
    violation_id: str
    timestamp: str
    person_track_id: str
    garbage_class: str
    confidence: float
    person_bbox: tuple
    garbage_center: tuple
    screenshot_b64: str
    screenshot_path: str
    clip_path: str = ""
    video_path: str = ""
    location: str = "Unknown"
    frame_number: int = 0
    throw_speed: float = 0.0

    def to_dict(self) -> dict:
        return {
            "violation_id":             self.violation_id,
            "timestamp":                self.timestamp,
            "person_track_id":          self.person_track_id,
            "garbage_class":            self.garbage_class,
            "confidence":               round(self.confidence, 3),
            "screenshot_b64":           self.screenshot_b64,
            "screenshot_path":          self.screenshot_path,
            "clip_path":                self.clip_path,
            "video_path":               self.video_path,
            "location":                 self.location,
            "frame_number":             self.frame_number,
            "throw_speed_px_per_frame": round(self.throw_speed, 2),
        }

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def bbox_center(x1, y1, x2, y2):
    return (x1 + x2) // 2, (y1 + y2) // 2

def euclidean(p1, p2):
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))

def iou(b1, b2):
    ax1,ay1,ax2,ay2 = b1
    bx1,by1,bx2,by2 = b2
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)

def encode_b64(frame: np.ndarray, quality=85) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")

def encode_jpeg(frame: np.ndarray, quality=85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buf.tobytes()

def decode_jpeg(data: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Failed to decode JPEG frame")
    return frame

def write_clip(frames: list[tuple[int, bytes]], path: Path, fps: float) -> str:
    if not frames:
        raise ValueError("No frames available for clip")

    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    first_frame = decode_jpeg(frames[0][1])
    height, width = first_frame.shape[:2]
    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(path),
        ]

        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert process.stdin is not None
        try:
            for _, encoded in frames:
                process.stdin.write(decode_jpeg(encoded).tobytes())
            process.stdin.close()
            stderr = process.stderr.read() if process.stderr else b""
            returncode = process.wait()
            if returncode != 0:
                raise RuntimeError(stderr.decode("utf-8", errors="ignore") or f"ffmpeg exited with {returncode}")
            return str(path)
        except Exception:
            process.kill()
            raise

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    try:
        for _, encoded in frames:
            writer.write(decode_jpeg(encoded))
    finally:
        writer.release()

    return str(path)

def save_screenshot(frame: np.ndarray, vid: str) -> str:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = SCREENSHOTS_DIR / f"{vid}.jpg"
    cv2.imwrite(str(path), frame)
    return str(path)

def draw_overlay(frame, person_bbox, garbage_center, track_id, garbage_class, conf, speed):
    vis   = frame.copy()
    RED   = (0, 0, 220)
    ORG   = (0, 140, 255)
    WHITE = (255, 255, 255)
    FONT  = cv2.FONT_HERSHEY_SIMPLEX

    x1,y1,x2,y2 = person_bbox
    cv2.rectangle(vis, (x1,y1),(x2,y2), RED, 2)
    lbl = f"Offender #{track_id}"
    (tw,th),_ = cv2.getTextSize(lbl, FONT, 0.55, 1)
    cv2.rectangle(vis,(x1,y1-th-8),(x1+tw+4,y1),RED,-1)
    cv2.putText(vis, lbl, (x1+2,y1-4), FONT, 0.55, WHITE, 1, cv2.LINE_AA)

    gx,gy = garbage_center
    cv2.circle(vis,(gx,gy),12,ORG,2)
    cv2.putText(vis, f"{garbage_class} ({conf:.0%})", (gx+15,gy+5), FONT, 0.5, ORG, 1, cv2.LINE_AA)

    pc = bbox_center(*person_bbox)
    cv2.arrowedLine(vis,(gx,gy),pc,ORG,1,tipLength=0.03,line_type=cv2.LINE_AA)

    ts     = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    banner = f"  VIOLATION | {ts} | speed: {speed:.1f} px/f"
    cv2.rectangle(vis,(0,0),(frame.shape[1],28),(0,0,0),-1)
    cv2.putText(vis,banner,(6,19),FONT,0.52,(0,60,255),1,cv2.LINE_AA)
    return vis

# ---------------------------------------------------------------------------
# Detection Engine
# ---------------------------------------------------------------------------

class DetectionEngine:
    """
    YOLOv8 + DeepSORT + trajectory-based throwing detection.

    Throwing logic:
      For each active garbage track, check every frame:
        Signal A — newly appeared near a person (first seen within NEW_OBJECT_FRAMES)
        Signal B — moving fast (speed > MIN_VELOCITY) AND displaced (> MIN_DISPLACEMENT)
      Either signal + person within PROXIMITY_PIXELS → violation.
    """

    def __init__(
        self,
        source=0,
        model_path: str = "runs/garbage_detector/weights/best.pt",
        loop: Optional[asyncio.AbstractEventLoop] = None,
        queue: Optional[asyncio.Queue] = None,
        location: str = "Unknown",
        show_window: bool = False,
        server_url: str = DEFAULT_SERVER_URL,
    ):
        self.source      = source
        self.model_path  = model_path
        self.loop        = loop
        self.queue       = queue
        self.location    = location
        self.show_window = show_window
        self.server_url  = server_url.rstrip("/")

        self._stop   = threading.Event()
        self._thread = None

        self._last_violation: dict[int, float]    = {}
        self._garbage_tracks: dict[int, GarbageTrack] = {}
        self._next_gid       = 0
        self._prev_bboxes: list[tuple] = []   # [(bbox, obj_id), ...]
        self._fps = CLIP_FPS_FALLBACK
        self._clip_pre_frames = max(1, int(self._fps * CLIP_PRE_SECONDS))
        self._clip_post_frames = max(1, int(self._fps * CLIP_POST_SECONDS))
        self._frame_history: deque[tuple[int, bytes]] = deque(
            maxlen=self._clip_pre_frames + self._clip_post_frames + int(self._fps)
        )
        self._pending_clips: list[dict] = []

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="detection")
        self._thread.start()
        log.info("Detection thread started.")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------------

    def _run(self):
        model   = YOLO(self.model_path)
        model.fuse()
        tracker = DeepSort(max_age=TRACK_MAX_AGE, n_init=2, nms_max_overlap=0.7)
        cap     = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            log.error("Cannot open source: %s", self.source)
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps <= 1:
            fps = CLIP_FPS_FALLBACK
        self._fps = float(fps)
        self._clip_pre_frames = max(1, int(round(self._fps * CLIP_PRE_SECONDS)))
        self._clip_post_frames = max(1, int(round(self._fps * CLIP_POST_SECONDS)))
        self._frame_history = deque(
            maxlen=self._clip_pre_frames + self._clip_post_frames + int(self._fps)
        )
        self._pending_clips = []

        frame_num = 0
        log.info("Loop started.")

        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret:
                    # Video files should stop at EOF; live sources can keep retrying.
                    if isinstance(self.source, int):
                        continue
                    break

                frame_num += 1
                person_dets, garbage_dets = self._detect(model, frame)
                person_tracks = self._track_persons(tracker, person_dets, frame)
                self._update_garbage_tracks(garbage_dets, frame_num)
                self._check_throwing(frame, person_tracks, frame_num)
                self._frame_history.append((frame_num, encode_jpeg(frame, CLIP_JPEG_QUALITY)))
                self._flush_pending_clips(frame_num)

                if self.show_window:
                    self._draw_preview(frame, person_tracks, garbage_dets)
                    cv2.imshow("GarbageGuard v2", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            self._flush_pending_clips(frame_num, force=True)
            cap.release()
            if self.show_window:
                cv2.destroyAllWindows()

    # ------------------------------------------------------------------

    def _detect(self, model: YOLO, frame: np.ndarray):
        results = model(frame, conf=DETECTION_CONF, verbose=False)[0]
        person_dets, garbage_dets = [], []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            name = model.names[cls_id]

            if name == "person" or cls_id == 0:
                person_dets.append({"bbox":(x1,y1,x2,y2), "conf":conf})
            elif name in GARBAGE_CLASSES:
                garbage_dets.append({
                    "bbox":(x1,y1,x2,y2), "class":name,
                    "conf":conf, "center":bbox_center(x1,y1,x2,y2),
                })

        return person_dets, garbage_dets

    def _track_persons(self, tracker, person_dets, frame):
        if not person_dets:
            return []
        ds_in = [
            ([d["bbox"][0],d["bbox"][1],
              d["bbox"][2]-d["bbox"][0],d["bbox"][3]-d["bbox"][1]],
             d["conf"], 0)
            for d in person_dets
        ]
        return [t for t in tracker.update_tracks(ds_in, frame=frame) if t.is_confirmed()]

    def _update_garbage_tracks(self, garbage_dets, frame_num):
        matched, new_prev = set(), []

        for det in garbage_dets:
            bbox = det["bbox"]
            cx,cy = det["center"]
            best_id, best_iou = None, 0.3

            for prev_bbox, obj_id in self._prev_bboxes:
                score = iou(bbox, prev_bbox)
                if score > best_iou:
                    best_iou, best_id = score, obj_id

            if best_id is not None and best_id not in matched:
                self._garbage_tracks[best_id].update(cx, cy, frame_num, det["conf"])
                matched.add(best_id)
                new_prev.append((bbox, best_id))
            else:
                oid = self._next_gid; self._next_gid += 1
                t = GarbageTrack(
                    obj_id=oid, class_name=det["class"],
                    confidence=det["conf"],
                    first_seen_frame=frame_num, last_seen_frame=frame_num,
                )
                t.update(cx, cy, frame_num, det["conf"])
                self._garbage_tracks[oid] = t
                new_prev.append((bbox, oid))

        self._prev_bboxes = new_prev
        stale = [oid for oid,t in self._garbage_tracks.items()
                 if frame_num - t.last_seen_frame > TRAJ_HISTORY * 2]
        for oid in stale:
            del self._garbage_tracks[oid]

    def _check_throwing(self, frame, person_tracks, frame_num):
        if not person_tracks:
            return

        for obj_id, gt in self._garbage_tracks.items():
            if gt.triggered or len(gt.positions) < 2:
                continue

            newly_appeared = (frame_num - gt.first_seen_frame) <= NEW_OBJECT_FRAMES
            fast_moving    = gt.speed > MIN_VELOCITY
            far_displaced  = gt.total_displacement > MIN_DISPLACEMENT

            if not (newly_appeared or (fast_moving and far_displaced)):
                continue

            # Find closest person
            gc = gt.center
            closest_track, closest_bbox, min_dist = None, None, float("inf")

            for pt in person_tracks:
                pb   = list(map(int, pt.to_tlbr()))
                pc   = bbox_center(*pb)
                dist = euclidean(gc, pc)
                if dist < min_dist:
                    min_dist, closest_track, closest_bbox = dist, pt, pb

            if closest_track is None or min_dist > PROXIMITY_PIXELS:
                continue

            tid = str(closest_track.track_id)
            now = time.time()
            if now - self._last_violation.get(tid, 0) < COOLDOWN_SECONDS:
                continue

            gt.triggered = True
            self._last_violation[tid] = now
            self._fire(frame, tid, tuple(closest_bbox), gt, frame_num)

    def _fire(self, frame, track_id, person_bbox, gt: GarbageTrack, frame_num):
        vid  = f"VIO-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{track_id}"
        ts   = datetime.now().isoformat()
        vis  = draw_overlay(frame, person_bbox, gt.center,
                            track_id, gt.class_name, gt.confidence, gt.speed)
        preview_b64 = encode_b64(vis)

        log.info(
            "VIOLATION detected | %s | person=%s | item=%s | speed=%.1fpx/f | disp=%.0fpx",
            vid, track_id, gt.class_name, gt.speed, gt.total_displacement,
        )

        self._pending_clips.append({
            "violation_id": vid,
            "timestamp": ts,
            "person_track_id": track_id,
            "garbage_class": gt.class_name,
            "confidence": gt.confidence,
            "person_bbox": person_bbox,
            "garbage_center": gt.center,
            "screenshot_b64": preview_b64,
            "location": self.location,
            "frame_number": frame_num,
            "throw_speed": gt.speed,
            "trigger_frame": frame_num,
        })

    def _flush_pending_clips(self, current_frame_num: int, force: bool = False):
        if not self._pending_clips:
            return

        ready: list[dict] = []
        remaining: list[dict] = []

        for item in self._pending_clips:
            due_frame = item["trigger_frame"] + self._clip_post_frames
            if force or current_frame_num >= due_frame:
                ready.append(item)
            else:
                remaining.append(item)

        self._pending_clips = remaining

        if not ready:
            return

        history = list(self._frame_history)
        for item in ready:
            start_frame = item["trigger_frame"] - self._clip_pre_frames
            end_frame = item["trigger_frame"] + self._clip_post_frames
            clip_frames = [(fn, data) for fn, data in history if start_frame <= fn <= end_frame]

            if not clip_frames and history:
                clip_frames = history[:]

            if not clip_frames:
                log.warning("Skipping clip save for %s: no frames available", item["violation_id"])
                continue

            clip_path = CLIP_DIR / f'{item["violation_id"]}.mp4'
            try:
                write_clip(clip_frames, clip_path, self._fps)
            except Exception:
                log.exception("Failed to save clip for %s", item["violation_id"])
                continue

            v = Violation(
                violation_id=item["violation_id"],
                timestamp=item["timestamp"],
                person_track_id=item["person_track_id"],
                garbage_class=item["garbage_class"],
                confidence=item["confidence"],
                person_bbox=item["person_bbox"],
                garbage_center=item["garbage_center"],
                screenshot_b64=item["screenshot_b64"],
                screenshot_path=str(clip_path),
                clip_path=str(clip_path),
                video_path=str(clip_path),
                location=item["location"],
                frame_number=item["frame_number"],
                throw_speed=item["throw_speed"],
            )

            log.info("CLIP saved -> %s | %s", clip_path, item["violation_id"])

            if self.loop and self.queue:
                asyncio.run_coroutine_threadsafe(self.queue.put(v.to_dict()), self.loop)

            self._send_violation_to_server(v, clip_path)

    def _send_violation_to_server(self, violation: Violation, clip_path: Path):
        if not self.server_url:
            return

        try:
            clip_bytes = clip_path.read_bytes()
            payload = violation.to_dict()
            payload["throw_speed"] = payload.pop("throw_speed_px_per_frame", 0.0)
            payload.update({
                "clip_b64": base64.b64encode(clip_bytes).decode("utf-8"),
                "clip_filename": clip_path.name,
            })

            request = urllib_request.Request(
                f"{self.server_url}/api/violations",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with urllib_request.urlopen(request, timeout=20) as response:
                if response.status >= 400:
                    raise RuntimeError(f"Server returned HTTP {response.status}")

            log.info("Violation sent to server -> %s", violation.violation_id)
        except urllib_error.URLError as exc:
            log.warning("Could not send violation to server: %s", exc)
        except Exception:
            log.exception("Failed to publish violation %s", violation.violation_id)

    def _draw_preview(self, frame, person_tracks, garbage_dets):
        FONT = cv2.FONT_HERSHEY_SIMPLEX
        for t in person_tracks:
            x1,y1,x2,y2 = map(int, t.to_tlbr())
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,200,80),1)
            cv2.putText(frame,f"#{t.track_id}",(x1,y1-4),FONT,0.45,(0,200,80),1)
        for d in garbage_dets:
            x1,y1,x2,y2 = d["bbox"]
            cv2.rectangle(frame,(x1,y1),(x2,y2),(220,120,0),1)
            cv2.putText(frame,d["class"],(x1,y1-4),FONT,0.4,(220,120,0),1)
        for _,gt in self._garbage_tracks.items():
            pts = list(gt.positions)
            for i in range(1,len(pts)):
                cv2.line(frame,pts[i-1][:2],pts[i][:2],(0,200,255),1)

# ---------------------------------------------------------------------------
# Standalone
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",   default="test.mp4")
    parser.add_argument("--model",    default="yolov8s.pt")
    parser.add_argument("--location", default="Test Camera")
    parser.add_argument("--window",   action="store_true")
    parser.add_argument("--server",   default=DEFAULT_SERVER_URL)
    args = parser.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source

    class StandaloneEngine(DetectionEngine):
        def _fire(self, frame, track_id, person_bbox, gt, frame_num):
            vid  = f"VIO-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{track_id}"
            vis  = draw_overlay(frame, person_bbox, gt.center,
                                track_id, gt.class_name, gt.confidence, gt.speed)
            path = save_screenshot(vis, vid)
            log.info("VIOLATION saved → %s | %s | speed=%.1f", path, gt.class_name, gt.speed)

    engine = DetectionEngine(
        source=source, model_path=args.model,
        location=args.location, show_window=args.window,
        server_url=args.server,
    )
    try:
        engine.start()
        log.info("Running — Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        engine.stop()
