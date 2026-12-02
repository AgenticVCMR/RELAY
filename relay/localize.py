"""Localization: the VLM answers the start and the end of the moment in the top-ranked video.

All queries of a video go through one thread whose base turn shows the frames of the whole video (video prompt
caching). When these frames are sparse (at most half of MAX_FPS), a second call looks again at denser frames of the
first answer, widened by one frame step on each side.
"""

from pydantic import model_validator

from .frames import sample_times, timestamped
from .llm import Strict, Thread, retry
from .prompts import LOCALIZE_BASE, LOCALIZE_SYSTEM, LOCALIZE_TASK, LOCALIZE_USER

FRAMES = 120
MAX_FPS = 4.0


class Span(Strict):
    start: float
    end: float

    @model_validator(mode="after")
    def ordered(self):
        if self.end < self.start:
            raise ValueError("end must not precede start")
        return self


def video_thread(vlm, read, duration):
    """The thread of a video. ``read(times)`` returns its JPEG frames at ``times``."""
    times, _ = sample_times(0.0, duration, FRAMES, MAX_FPS)
    return Thread(vlm, LOCALIZE_SYSTEM, [*timestamped(times, read(times)), LOCALIZE_BASE], Span)


def inside(span, low, high):
    start = min(max(span.start, low), high)
    return start, min(max(span.end, start), high)


def localize(vlm, thread, read, query, duration):
    """The moment (start, end) of ``query`` in the video of ``thread``, in seconds inside [0, duration]."""
    _, fps = sample_times(0.0, duration, FRAMES, MAX_FPS)
    prompt = LOCALIZE_USER.format(step=1 / fps, query=query, task=LOCALIZE_TASK)
    start, end = inside(retry(lambda: thread.parse([prompt], Span)), 0.0, duration)
    if fps > MAX_FPS / 2:
        return start, end
    low, high = max(0.0, start - 1 / fps), min(duration, end + 1 / fps)
    times, fps = sample_times(low, high, FRAMES, MAX_FPS)
    user = [*timestamped(times, read(times)), LOCALIZE_USER.format(step=1 / fps, query=query, task=LOCALIZE_TASK)]
    return inside(retry(lambda: vlm.parse(LOCALIZE_SYSTEM, user, Span)), low, high)
