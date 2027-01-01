"""Three invented rats that move in an arena by simple rules.

The live example of the documentation shows them in a video. The example files of the
guides contain their tracks and annotations, as other software exports them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import polars as pl
from numpy.typing import NDArray

Points = NDArray[np.float64]
# Start, stop, actor, recipient and behavior. The stop is part of the interval.
Interval = tuple[int, int, str, str, str]

RATS = ["rat_a", "rat_b", "rat_c"]
KEYPOINTS = [
    *("snout", "left_ear", "right_ear", "neck", "left_hip", "right_hip"),
    *("tail_base", "tail_mid", "tail_tip"),
]
WIDTH, HEIGHT = 640, 480
# Speed in pixels per second and distance to the recipient in pixels.
MOVEMENT = {
    "approach": (80.0, 95.0),
    "following": (105.0, 90.0),
    "attack": (190.0, 48.0),
}
ROAMING_SPEED, FLEEING_SPEED = 45.0, 100.0
# Lengths of the parts of a rat in pixels: neck to tail base, and the two halves of the
# tail.
LINKS = (50.0, 30.0, 30.0)

# The example files: 120 frames per session, with 30 frames per second.
FRAMES, RATE = 120, 30
SESSIONS = ["session_01", "session_02"]
NEW_SESSION = "session_03"  # without annotations
# In every session, each rat approaches and attacks the next one, then follows and
# attacks the other one. It shows each behavior in 30 frames.
ANNOTATIONS: list[Interval] = [
    (start, stop, actor, RATS[(i + step) % len(RATS)], behavior)
    for i, actor in enumerate(RATS)
    for start, stop, step, behavior in [
        (0, 29, 1, "approach"),
        (30, 44, 1, "attack"),
        (45, 74, 2, "following"),
        (75, 89, 2, "attack"),
    ]
]


def unit(angle: float) -> Points:
    """Direction of an angle."""
    return np.array([np.cos(angle), np.sin(angle)])


class Rat:
    """A rat.

    Its head turns toward a goal, and its body follows the neck like a chain.
    """

    def __init__(self, neck: Points, heading: float) -> None:
        self.heading: float = heading
        self.speed: float = 0.0
        self.goal: Points = neck
        self.chain: list[Points] = [neck]
        for link in LINKS:
            self.chain.append(self.chain[-1] - link * unit(heading))

    def move(self, goal: Points, speed: float, rate: int) -> None:
        """Move for one of ``rate`` frames per second.

        The speed and the direction change gradually.
        """
        offset = goal - self.chain[0]
        turn = np.arctan2(offset[1], offset[0]) - self.heading
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        self.speed += 0.15 * (speed - self.speed)
        limit = 0.02 + 0.001 * self.speed
        self.heading += float(np.clip(0.2 * turn, -limit, limit))
        self.chain[0] = self.chain[0] + self.speed / rate * unit(self.heading)
        for index, link in enumerate(LINKS, start=1):
            offset = self.chain[index] - self.chain[index - 1]
            self.chain[index] = self.chain[index - 1] + link * offset / np.linalg.norm(
                offset
            )

    def keypoints(self) -> Points:
        """Positions in the order of ``KEYPOINTS``."""
        neck, tail_base, tail_mid, tail_tip = self.chain
        head, body = unit(self.heading), (neck - tail_base) / LINKS[0]
        head_side, body_side = (np.array([-y, x]) for x, y in (head, body))
        ears, hips = neck + 9 * head, tail_base + 14 * body
        return np.array(
            [
                neck + 28 * head,
                *(ears - 9 * head_side, ears + 9 * head_side),
                neck,
                *(hips - 14 * body_side, hips + 14 * body_side),
                *(tail_base, tail_mid, tail_tip),
            ]
        )


def simulate(
    intervals: Sequence[Interval], frames: int, *, rate: int, seed: int
) -> Points:
    """Keypoints of all rats in the shape ``(rats, frames, keypoints, 2)``.

    The rats show the behaviors in ``intervals``, and roam in the rest of the time.
    """
    random = np.random.default_rng(seed)
    low, high = np.array([90.0, 90.0]), np.array([WIDTH - 90.0, HEIGHT - 90.0])
    starts = np.array([[130.0, 360.0], [430.0, 130.0], [520.0, 370.0]])
    rats = {
        rat: Rat(starts[i], random.uniform(-np.pi, np.pi)) for i, rat in enumerate(RATS)
    }
    keypoints = np.empty((len(RATS), frames, len(KEYPOINTS), 2))
    for frame in range(frames):
        active = [row for row in intervals if row[0] <= frame <= row[1]]
        for index, (name, rat) in enumerate(rats.items()):
            if np.linalg.norm(rat.goal - rat.chain[0]) < 40:
                rat.goal = random.uniform(low, high)
            goal, speed = rat.goal, ROAMING_SPEED
            for _, _, actor, recipient, behavior in active:
                if name == recipient:
                    speed = FLEEING_SPEED if behavior != "approach" else 12.0
                if name == actor:
                    fastest, distance = MOVEMENT[behavior]
                    # The end of the approach and the attack is the body of the other
                    # rat.
                    goal = (rats[recipient].chain[0] + rats[recipient].chain[1]) / 2
                    gap = float(np.linalg.norm(goal - rat.chain[0]))
                    speed = fastest * float(
                        np.clip((gap - distance) / 30 + 0.5, 0.05, 1)
                    )
            rat.move(goal, speed, rate)
            keypoints[index, frame] = rat.keypoints()
    return keypoints + random.normal(0, 0.4, keypoints.shape)


def track_table(seed: int) -> pl.DataFrame:
    """The tracks of a session, with a column for each coordinate.

    Some keypoints are missing, and one rat is not detected in some of the frames.
    """
    keypoints = simulate(ANNOTATIONS, FRAMES, rate=RATE, seed=seed)
    missing = np.random.default_rng(seed).random(keypoints.shape[:3]) < 0.01
    keypoints[missing] = np.nan
    keypoints[seed % len(RATS), 100:105] = np.nan
    return pl.DataFrame(
        {
            f"{rat}_{keypoint}_{axis}": keypoints[r, :, k, a]
            for r, rat in enumerate(RATS)
            for k, keypoint in enumerate(KEYPOINTS)
            for a, axis in enumerate("xy")
        }
    ).fill_nan(None)


def annotation_table() -> pl.DataFrame:
    """The annotations in seconds, with exclusive stops.

    The times are between two frames, as in most exports.
    """
    rows = [
        (session, *names, start / RATE + 0.01, (stop + 1) / RATE + 0.01)
        for session in SESSIONS
        for start, stop, *names in ANNOTATIONS
    ]
    columns = ["session", "actor", "recipient", "behavior", "start", "stop"]
    return pl.DataFrame(rows, schema=columns, orient="row")


def write_files(folder: Path) -> None:
    """Write the example files of the guides."""
    for seed, session in enumerate([*SESSIONS, NEW_SESSION]):
        track_table(seed).write_csv(folder / f"{session}.csv", float_precision=1)
    annotation_table().write_csv(folder / "scores.csv", float_precision=2)


def write_archive(path: Path) -> None:
    """Write the example files of the guides into a zip file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder, ZipFile(path, "w", ZIP_DEFLATED) as archive:
        write_files(Path(folder))
        for file in sorted(Path(folder).iterdir()):
            archive.write(file, file.name)
