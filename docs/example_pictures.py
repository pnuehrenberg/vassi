"""Draw the pictures for the page of examples.

Each picture shows one pair of animals from the second figure of a notebook.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from vassi.containers.dataset import Dataset

DOCS = Path(__file__).parent
EXAMPLES = DOCS.parent / "examples"
sys.path.append(str(EXAMPLES))
from example_data import cichlids, figures, flies, mice  # noqa: E402

# The group, the two animals, the timestamp, and the number of timestamps between the
# drawn postures
PAIRS = {
    mice: ("mouse064", ("resident", "intruder"), 2430, 6),
    cichlids: ("A", (6, 14), 6900, 6),
    flies: ("group_4", (329, 323), 17726, 15),
}
WIDTH, HEIGHT = 2.8, 2.1  # inches


def main() -> None:
    folder = DOCS / "_static" / "examples"
    folder.mkdir(exist_ok=True)
    for animal, (group_name, identities, timestamp, step) in PAIRS.items():
        tracks, _ = animal.download(EXAMPLES / "data")
        group = Dataset.from_file(tracks, element_type="individual").get(group_name)
        pair = [
            group.get(identity)
            .trajectory.slice_at(timestamp - 2 * step, timestamp)
            .column("keypoints")[::step]
            for identity in identities
        ]
        names = ("actor", "neighbor" if animal is flies else "recipient")
        with plt.rc_context({**figures.STYLE, "figure.constrained_layout.use": False}):
            figure = plt.figure(figsize=(WIDTH, HEIGHT))
            # Room for the names above and below
            axes = figure.add_axes((0.02, 0.12, 0.96, 0.76), aspect="equal")
            figures.draw_pair(axes, animal, pair, names)
            axes.invert_yaxis()
            axes.axis("off")
            name = animal.__name__.rpartition(".")[-1]
            figure.savefig(folder / f"{name}.png", dpi=300)


if __name__ == "__main__":
    main()
