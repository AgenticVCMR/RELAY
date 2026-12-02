"""Ranking: notes written once per candidate video, the candidates of each query ranked from their notes, and that
ranking fused with the search ranking by reciprocal rank fusion."""

from typing import Annotated

from pydantic import Field, create_model, model_validator

from .frames import sample_times, timestamped
from .llm import Strict, retry
from .prompts import NOTES_RANK_SYSTEM, NOTES_RANK_USER, NOTES_RANK_VIDEO, NOTES_SYSTEM, NOTES_USER

FRAMES = 64
MAX_FPS = 2.0
FUSION = 60  # the RRF constant k


class NoteStep(Strict):
    start: float
    end: float
    event: str


class Notes(Strict):
    """Notes of a video: its place, people and objects, and a timeline of what happens."""

    place: str
    people: list[str]
    objects: list[str]
    timeline: list[NoteStep] = Field(min_length=1)


class Ordering(Strict):
    @model_validator(mode="after")
    def each_video_once(self):
        if len(set(self.order)) != len(self.order):
            raise ValueError("every video must appear exactly once in the order")
        return self


def ranking(count):
    """The answer schema of the ranking of ``count`` videos numbered from 1: all of them, best first."""
    number = Annotated[int, Field(ge=1, le=count)]
    return create_model("Ranking", __base__=Ordering, order=(list[number], Field(min_length=count, max_length=count)))


def write(vlm, read, duration):
    """The notes of a video (a dict, see Notes). ``read(times)`` returns its JPEG frames at ``times``."""
    times, fps = sample_times(0.0, duration, FRAMES, MAX_FPS)
    user = [*timestamped(times, read(times)), NOTES_USER.format(step=1 / fps, duration=duration)]
    return retry(lambda: vlm.parse(NOTES_SYSTEM, user, Notes)).model_dump()


def text(notes):
    """The notes as the ranking prompt shows them."""
    lines = [f"Place: {notes['place']}", "People: " + "; ".join(notes["people"]),
             "Objects: " + "; ".join(notes["objects"]), "Timeline:"]
    lines += [f"{step['start']:.1f}-{step['end']:.1f} s: {step['event']}" for step in notes["timeline"]]
    return "\n".join(lines)


def rank(llm, query, notes):
    """One text-only call: the indices of ``notes`` (one per candidate video, in search order) best first."""
    user = "\n\n".join(NOTES_RANK_VIDEO.format(number=n, notes=text(each)) for n, each in enumerate(notes, 1))
    user += "\n\n" + NOTES_RANK_USER.format(query=query, count=len(notes))
    return [n - 1 for n in retry(lambda: llm.parse(NOTES_RANK_SYSTEM, user, ranking(len(notes)))).order]


def fuse(order):
    """``order`` (indices of the candidates best first, the candidates in search order) fused with the search order:
    each candidate scores 1 / (FUSION + its rank) in both, best first, ties in search order."""
    score = {index: 1 / (FUSION + 1 + order.index(index)) + 1 / (FUSION + 1 + index) for index in order}
    return sorted(range(len(order)), key=lambda index: (-score[index], index))
