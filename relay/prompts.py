"""The system and user prompts of the three model calls: notes, notes-based ranking and localization."""

NOTES_SYSTEM = """\
You watch a video and write notes from which someone who cannot see it can later tell whether a
description of a moment fits the video, and when that moment happens. You see frames of the whole
video in time order, each after its time in seconds. Write:
- place: the kind of room or place and what is in it (furniture, fixtures, colors);
- people: every person, with what they look like and what they wear (colors, clothing);
- objects: every object that a person touches, holds or uses, and other objects that stand out,
  each with its color, material and other visible details;
- timeline: everything that happens, in time order, each step with its start and end in seconds:
  who does what, to which object, where, and in which direction (opening or closing, picking up or
  putting down, sitting down or standing up). Include small actions, such as looking at something,
  smiling, sneezing or drinking.
Write only what the frames show.
"""
NOTES_USER = "The frames are {step:.2f} s apart; the video lasts {duration:.1f} s. Write the notes."

NOTES_RANK_SYSTEM = """\
You rank videos by how well they show the moment that a description describes. You cannot see the
videos: you see numbered videos, each as notes that someone wrote while watching it (the place, the
people, the objects, and a timeline of what happens with times in seconds), and then the
description. Order all the videos by their numbers, from the one that best shows the described
moment to the one that shows it least. Check the details: the action and its direction (opening or
closing, sitting down or standing up), the objects, the people and what they wear, the place. Notes
can leave a detail out: a detail that the notes do not mention counts less against a video than a
detail that they contradict.
"""
NOTES_RANK_VIDEO = "Video {number}:\n{notes}"
NOTES_RANK_USER = "Description: {query}\nOrder the {count} videos, best first."

LOCALIZE_SYSTEM = """\
You find the moment of a video that a description describes. You see frames of a part of the video
in time order, each after its time in seconds, and then the description and what to answer. Answer
times in seconds, as precisely as the spacing of the frames allows.
"""
# The base turn of a video's thread: the frames of the whole video, then this. Each query follows in a turn of its own.
LOCALIZE_BASE = ("Descriptions of moments of this video follow, one per message, each with what to answer. First "
                 "answer the start and the end of the whole video.")
LOCALIZE_USER = "The frames are {step:.2f} s apart.\nDescription: {query}\n{task}"
LOCALIZE_TASK = "Answer the start and the end of the moment."
