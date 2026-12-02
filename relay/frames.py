"""Video frames for the model: times sampled at the rate of a frame budget, decoded and encoded as JPEG."""

import math

import cv2

MAX_PIXELS = 448 * 448
JPEG_QUALITY = 90


def sample_times(start, end, budget, max_fps):
    """Frame times from ``start`` in steps of 1 / fps inside [start, end) (at most ``budget``, at least one), and fps:
    the budget over the window's length, at most ``max_fps``."""
    length = max(end - start, 0.0)
    fps = min(max_fps, budget / length) if length > 0 else max_fps
    count = max(1, min(budget, math.ceil(round(length * fps, 6))))
    return [start + k / fps for k in range(count)], fps


def timestamped(times, images):
    """Prompt parts: every frame after its time in seconds."""
    return [part for time, image in zip(times, images) for part in (f"{time:.2f} s", image)]


def read_frames(path, times):
    """JPEG bytes of the frames at ``times`` (seconds, ascending) of a video. A time after the last frame gets the last
    frame."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    fps, count = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    index, decoded, frame, images = -1, -1, None, []
    try:
        for time in times:
            target = min(round(time * fps), count - 1) if count > 0 else round(time * fps)
            while index < target and capture.grab():
                index += 1
            if index == target and index != decoded:
                ok, frame = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"cannot decode frame {index} of {path}")
                decoded = index
            if frame is None:
                raise RuntimeError(f"no frame decodes in {path} up to {time} s")
            images.append(encode(frame))
    finally:
        capture.release()
    return images


def encode(frame):
    """A frame as JPEG bytes, scaled down to at most MAX_PIXELS pixels."""
    height, width = frame.shape[:2]
    scale = (MAX_PIXELS / (width * height)) ** 0.5
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("cannot encode a frame as JPEG")
    return data.tobytes()
