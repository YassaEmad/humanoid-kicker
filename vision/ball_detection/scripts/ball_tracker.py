"""Ball distance and motion from YOLO bounding boxes.

Has no camera, window, YOLO or ROS code, so a ROS 2 node can import it as is:

    tracker = BallTracker(load_config(path))
    state = tracker.update(boxes, (width, height), stamp_seconds)
    state.to_dict()

boxes: iterable of (x1, y1, x2, y2, confidence) in pixels, image NOT mirrored.

Distance uses the pinhole model: distance = focal_px * ball_diameter / size_in_pixels.
Axes follow the ROS body convention, measured from the camera, in metres:
    x = forward, y = left, z = up
Motion is relative to the camera: if the camera moves, a still ball appears to move.
"""
import json
import math
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2
import numpy as np

WEAK_CONF = 0.03  # weakest YOLO box worth checking by colour

LOST, MEASURING, STATIC, MOVING = "LOST", "MEASURING", "STATIC", "MOVING"


@dataclass
class TrackerConfig:
    ball_diameter_m: float = 0.067  # real ball diameter: MEASURE YOUR BALL
    focal_px: float = 0.0           # 0 = not calibrated, estimated from default_hfov_deg
    focal_image_width: int = 0      # image width used when focal_px was calibrated
    default_hfov_deg: float = 60.0  # rough webcam field of view, used until calibrated
    window_s: float = 0.6           # history used to measure velocity
    min_samples: int = 4            # low enough for 10-15 FPS with missed frames
    start_speed_mps: float = 0.10   # above this a static ball becomes MOVING
    stop_speed_mps: float = 0.05    # below this a moving ball becomes STATIC
    noise_sigmas: float = 4.0       # motion must exceed this many sigmas of box jitter
    lost_after_s: float = 0.5       # no detection for this long = LOST
    max_jump_m: float = 0.7         # a bigger jump between frames is another ball


@dataclass
class BallState:
    stamp: float
    detected: bool = False            # seen in this very frame
    motion: str = LOST                # LOST / MEASURING / STATIC / MOVING
    direction: str = "NONE"           # e.g. "LEFT", "TOWARD", "LEFT+AWAY"
    distance_m: float | None = None   # straight line, camera to ball centre
    x_m: float | None = None          # forward
    y_m: float | None = None          # left
    z_m: float | None = None          # up
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    vz_mps: float = 0.0
    speed_mps: float = 0.0
    confidence: float = 0.0
    calibrated: bool = False          # False = distance is only a rough estimate
    clipped: bool = False             # box touches the image edge, position less reliable
    box: list | None = None           # x1, y1, x2, y2 in pixels; predicted if not detected

    def to_dict(self):
        return asdict(self)


def load_config(path):
    path = Path(path)
    if not path.exists():
        return TrackerConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in fields(TrackerConfig)}
    return TrackerConfig(**{k: v for k, v in data.items() if k in known})


def save_config(config, path):
    Path(path).write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")


def is_solid_ball(frame, box):
    """True if the box is about square and filled with one vivid colour, like a plastic ball."""
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    if w < 12 or h < 12 or not 0.75 < w / h < 1.33:
        return False
    inner = frame[int(y1 + 0.2 * h):int(y2 - 0.2 * h), int(x1 + 0.2 * w):int(x2 - 0.2 * w)]
    hue, sat, val = (c.astype(int) for c in cv2.split(cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)))
    vivid = (sat > 140) & (val > 60)
    if vivid.mean() < 0.7:
        return False
    main_hue = int(np.bincount(hue[vivid], minlength=180).argmax())
    distance = np.abs(hue - main_hue)
    same = np.minimum(distance, 180 - distance) <= 10  # hue wraps around at red
    return bool((vivid & same).mean() >= 0.7)


def accepted_boxes(frame, boxes, strong_conf):
    """Indexes of boxes to trust: confident ones, plus weak ones that look like a solid ball."""
    return [i for i, b in enumerate(boxes)
            if b[4] >= strong_conf or (b[4] >= WEAK_CONF and is_solid_ball(frame, b))]


class BallTracker:
    def __init__(self, config=None):
        self.config = config or TrackerConfig()
        self._reset()

    def _reset(self):
        self._samples = deque()  # (stamp, x, y, z, sigma_x, sigma_yz, size_px)
        self._center_px = None
        self._moving = False
        self._last = None

    def focal(self, image_width):
        c = self.config
        if c.focal_px > 0:
            return c.focal_px * image_width / (c.focal_image_width or image_width)
        return image_width / 2 / math.tan(math.radians(c.default_hfov_deg) / 2)

    def calibrate(self, known_distance_m, image_width):
        """Set the focal length from a still ball at a known distance, or return None."""
        if len(self._samples) < self.config.min_samples:
            return None
        size = float(np.median([s[6] for s in self._samples]))
        self.config.focal_px = size * known_distance_m / self.config.ball_diameter_m
        self.config.focal_image_width = int(image_width)
        self._reset()
        return self.config.focal_px

    def update(self, boxes, image_size, stamp):
        boxes = list(boxes)
        if not boxes:
            return self._missed(stamp)

        # Prefer the ball already being followed, so two balls do not alternate.
        if self._center_px is not None:
            px, py = self._center_px
            box = min(boxes, key=lambda b: math.hypot((b[0] + b[2]) / 2 - px,
                                                      (b[1] + b[3]) / 2 - py))
        else:
            box = max(boxes, key=lambda b: b[4])
        x1, y1, x2, y2, conf = (float(v) for v in box)
        if x2 - x1 < 1 or y2 - y1 < 1:
            return self._missed(stamp)

        c = self.config
        width, height = image_size
        clipped = x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2
        # A cut-off ball keeps its true size on the longer side only.
        size = max(x2 - x1, y2 - y1) if clipped else ((x2 - x1) + (y2 - y1)) / 2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        focal = self.focal(width)
        x = focal * c.ball_diameter_m / size
        y = -(cx - width / 2) * x / focal
        z = -(cy - height / 2) * x / focal

        if self._samples:
            t, px, py, pz = self._samples[-1][:4]
            if (stamp <= t or stamp - t > c.lost_after_s
                    or math.dist((x, y, z), (px, py, pz)) > c.max_jump_m):
                self._reset()
        self._center_px = (cx, cy)
        # Position error caused by one pixel of box jitter.
        self._samples.append((stamp, x, y, z, x / size, x / focal, size))
        while stamp - self._samples[0][0] > c.window_s:
            self._samples.popleft()

        state = BallState(stamp=stamp, detected=True, motion=MEASURING, confidence=conf,
                          calibrated=c.focal_px > 0, clipped=clipped,
                          box=[x1, y1, x2, y2])
        data = np.array(self._samples)
        pos = np.median(data[:, 1:4], axis=0)
        span = data[-1, 0] - data[0, 0]
        if len(data) >= c.min_samples and span >= c.window_s * 0.5:
            pos = self._motion(state, data)
        state.x_m, state.y_m, state.z_m = (float(p) for p in pos)
        state.distance_m = float(np.linalg.norm(pos))
        self._last = state
        return state

    def _motion(self, state, data):
        """Fit a straight line to the recent positions; its slope is the velocity."""
        c = self.config
        t = data[:, 0] - data[:, 0].mean()
        pos = data[:, 1:4]
        mean = pos.mean(axis=0)
        stt = float((t ** 2).sum())
        vel = (t[:, None] * (pos - mean)).sum(axis=0) / stt
        residual = pos - mean - t[:, None] * vel
        sigma = np.sqrt((residual ** 2).sum(axis=0) / (len(t) - 2))
        jitter = data[:, [4, 5, 5]].mean(axis=0) * 0.5  # never trust below half a pixel
        noise = c.noise_sigmas * np.maximum(sigma, jitter) / math.sqrt(stt)

        # Depth is far noisier than sideways motion, so each axis has its own limit.
        limit = np.maximum(c.stop_speed_mps if self._moving else c.start_speed_mps, noise)
        active = np.abs(vel) > limit
        self._moving = bool(active.any())
        if not self._moving:
            state.motion = STATIC
            return np.median(pos, axis=0)

        vel = np.where(active, vel, 0.0)
        speed = float(np.linalg.norm(vel))
        names = (("AWAY", "TOWARD"), ("LEFT", "RIGHT"), ("UP", "DOWN"))
        # Name only the axes that carry a real share of the motion.
        parts = [names[i][0 if vel[i] > 0 else 1] for i in (1, 2, 0)
                 if abs(vel[i]) > 0.35 * speed]
        state.motion = MOVING
        state.direction = "+".join(parts)
        state.vx_mps, state.vy_mps, state.vz_mps = (float(v) for v in vel)
        state.speed_mps = speed
        return mean + t[-1] * vel

    def _missed(self, stamp):
        """Briefly predict where the ball went; report LOST after lost_after_s."""
        if self._last is None or stamp - self._last.stamp > self.config.lost_after_s:
            self._reset()
            return BallState(stamp=stamp, calibrated=self.config.focal_px > 0)
        last = self._last
        held = BallState(**asdict(last))
        dt = stamp - last.stamp
        if last.motion == MOVING and last.x_m + last.vx_mps * dt > 0.05:
            held.x_m = last.x_m + last.vx_mps * dt
            held.y_m = last.y_m + last.vy_mps * dt
            held.z_m = last.z_m + last.vz_mps * dt
            held.distance_m = math.sqrt(held.x_m ** 2 + held.y_m ** 2 + held.z_m ** 2)
            # Move and scale the drawn box by the same predicted motion.
            x1, y1, x2, y2 = last.box
            scale = last.x_m / held.x_m
            focal = (x2 - x1 + y2 - y1) / 2 * last.x_m / self.config.ball_diameter_m
            cx = (x1 + x2) / 2 - focal * (held.y_m / held.x_m - last.y_m / last.x_m)
            cy = (y1 + y2) / 2 - focal * (held.z_m / held.x_m - last.z_m / last.x_m)
            half_w, half_h = (x2 - x1) / 2 * scale, (y2 - y1) / 2 * scale
            held.box = [cx - half_w, cy - half_h, cx + half_w, cy + half_h]
        held.stamp, held.detected, held.confidence = stamp, False, 0.0
        return held
