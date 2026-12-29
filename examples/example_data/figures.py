"""Draw the figures of the example notebooks."""

# matplotlib returns the drawn objects, and these functions do not use them.
# pyright: reportUnusedCallResult=false

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from colorsys import hls_to_rgb, rgb_to_hls
from typing import Literal, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
from matplotlib.textpath import TextPath
from matplotlib.transforms import (
    Bbox,
    BboxTransformTo,
    ScaledTranslation,
    Transform,
    blended_transform_factory,
)
from numpy.typing import NDArray
from scipy.interpolate import make_interp_spline

from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers.dyad import AnnotatedPredictedDyad
from vassi.containers.group import Group
from vassi.containers.individual import AnnotatedPredictedIndividual
from vassi.tabular_intervals import QuantizedIntervalTable

type Position = tuple[float, float]
type Points = NDArray[np.float64]  # x and y of each point
type Complex = NDArray[np.complexfloating]
type Element = AnnotatedPredictedIndividual | AnnotatedPredictedDyad

# The red and the blue of vassi.review, with their chroma in OKLCH reduced to 85%. They
# are then about as saturated as the colors of the behaviors.
ACTOR, RECIPIENT, OTHERS = "#F3756F", "#79D2F6", "#CCCCCC"
INK, PALE_INK = "#222222", "#B8B8B8"
TIMELINE = {
    "annotated": "#67A9CF",
    "predicted": "#EF8A62",
    "predicted outside the annotated time": "#F7C5B1",
    "annotated time": "#DDDDDD",
    "probability": INK,
}

WIDTH = 8.44  # inches. With the margin of Jupyter, at most 864 pixels on the page.
MARGIN = 1.05  # the size of the plane that is shown, relative to the drawing
GAP = 0.04  # inches (8 pixels) from a box to the thing that it names or to the next box
BOX = 0.32  # inches, the height of the boxes at a matrix
STYLE = {
    "figure.dpi": 200,  # sharp on a high-resolution screen
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0,
    "figure.constrained_layout.h_pad": 0,
    "figure.constrained_layout.hspace": 0,
    "figure.constrained_layout.wspace": 0.05,
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.7,
}


class Animal(Protocol):
    """A module with the drawing of an animal from above, with its head on the right.

    All positions are x and y in the units of the tracks. y points down as in a video,
    and is negative on the left side of the animal.

    Attributes:
        POSE: The keypoints in the order of the tracks, with their positions.
        LABELS: The positions of the names of the keypoints.
        LINES: The keypoints to connect. The first line goes from the head to the back.
        COLORS: The color of each category of behavior.
        SHAPES: The keypoints that a shape follows, its shade, and its outline. The
            shade is 0 for white, 0.5 for the color of the animal at half strength, and
            1 for a dark shade of it. A shape with the shade 0 has only a contour, and
            one with more than 0.5 has none. Earlier postures show only shapes with a
            shade from 0.4 to 0.5. The outline consists of the control points of the
            left side, and the right side is its mirror image. An outline that starts
            and ends in the middle, at ``y = 0``, forms one shape with the mirror
            image. Any other outline forms two, and the right one follows the keypoints
            with ``right`` in place of ``left`` in their names.
    """

    @property
    def POSE(self) -> Mapping[str, Position]: ...
    @property
    def LABELS(self) -> Mapping[str, Position]: ...
    @property
    def LINES(self) -> Sequence[Sequence[str]]: ...
    @property
    def COLORS(self) -> Mapping[str, str]: ...
    @property
    def SHAPES(
        self,
    ) -> Mapping[str, tuple[Sequence[str], float, Sequence[Position]]]: ...


def pose_layout(animal: Animal, scale_bar: tuple[float, str]) -> None:
    """Draw an animal from above, with the names of its keypoints.

    Args:
        animal: The module with the drawing.
        scale_bar: The length of the scale bar, and its unit.
    """
    with plt.rc_context({**STYLE, "lines.markersize": 5.5}):
        ax = _figure(2.7).subplots()
        _draw_animal(ax, animal, np.array(list(animal.POSE.values())), OTHERS)
        for name, position in animal.LABELS.items():
            ax.annotate(
                name,
                animal.POSE[name],
                position,
                ha="center",
                va="center",
                arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6, "shrinkB": 4},
            )
        height = 2.4 * max(abs(y) for _, y in animal.LABELS.values())
        _show_part(ax, 3.2 * height, height)  # the full width of the figure
        _draw_scale_bar(ax, *scale_bar)
        plt.show()


def postures(
    animal: Animal,
    pairs: Mapping[str, Sequence[Points]],
    names: tuple[str, str],
    scale_bar: tuple[float, str],
) -> None:
    """Draw a pair of animals for each behavior, with the actor pointing to the right.

    Args:
        animal: The module with the drawing.
        pairs: The keypoints of the actor and of the other animal for each behavior, in
            arrays of shape ``(timestamps, keypoints, 2)``. The last timestamp is drawn
            in full, and the earlier ones as transparent shapes. A key can join several
            behaviors with ``and``. Each of them needs a color in ``COLORS``.
        names: What to call the actor and the other animal.
        scale_bar: The length of the scale bar, and its unit.
    """
    rows = math.ceil(len(pairs) / 3)
    with plt.rc_context(STYLE):
        axes = list(_figure(rows).subplots(rows, 3, squeeze=False).flat)
        while len(axes) > len(pairs):
            axes.pop().remove()
        for ax, pair in zip(axes, pairs.values()):
            draw_pair(ax, animal, pair, names)
        _finish(axes, 3, animal, list(pairs), scale_bar)


def arena(
    animal: Animal,
    behavior: str,
    group: Group,
    timestamps: tuple[int, int],
    dot_spacing: int,
    names: Mapping[int | str, str],
    scale_bar: tuple[float, str],
) -> None:
    """Draw a group at one timestamp, with the paths of the animals.

    The dots are the positions every `dot_spacing` timestamps, counted back from the
    timestamp to draw. A position is the mean of the keypoints. A smooth curve connects
    the dots. Older dots are smaller, and older parts of the curve are thinner.

    Args:
        animal: The module with the drawing.
        behavior: The behavior of the actor.
        group: The individuals. They need tracks between the two timestamps.
        timestamps: Where the paths start, and the timestamp to draw.
        dot_spacing: Number of timestamps from one dot to the next.
        names: What to call the actor, which comes first, and the other individuals to
            highlight. The rest of the group is gray.
        scale_bar: The length of the scale bar, and its unit.
    """
    tracks = {
        key: individual.trajectory.slice_at(*timestamps).column("keypoints")
        for key, individual in group
    }
    actor, *others = names
    colors: dict[object, str] = {actor: ACTOR, **dict.fromkeys(others, RECIPIENT)}
    with plt.rc_context({**STYLE, "lines.linewidth": 0.8, "lines.markersize": 2.5}):
        ax = _figure(1).subplots()
        grays = [key for key in tracks if key not in names]
        paths = {key: tracks[key].mean(axis=1) for key in [*grays, *others, actor]}
        for key, path in paths.items():
            _draw_animal(ax, animal, tracks[key][-1], colors.get(key, OTHERS))
            ax.update_datalim(path)
        # The length of one point (1/72 inch) in the units of the tracks
        point = MARGIN * ax.dataLim.width / WIDTH / 72
        for key, path in paths.items():
            newest_first = path[::-dot_spacing]
            _draw_path(ax, newest_first, colors.get(key, OTHERS), point)
        named = [(names[key], tracks[key][-1], colors[key]) for key in names]
        _write_names(ax, animal, named, [paths[key] for key in [*names, *grays]])
        _finish([ax], 1, animal, [behavior], scale_bar)


def draw_pair(
    ax: Axes,
    animal: Animal,
    pair: Sequence[Points],
    names: tuple[str, str],
) -> None:
    """Draw the actor on top of the other animal, and rotate both so that the actor
    points to the right.

    Args:
        ax: The axes to draw on.
        animal: The module with the drawing.
        pair: The keypoints of the actor and of the other animal, as in `postures`.
        names: What to call the actor and the other animal.
    """
    keypoints, line = list(animal.POSE), animal.LINES[0]
    head, rear = pair[0][-1][[keypoints.index(line[0]), keypoints.index(line[-1])]]
    x, y = (head - rear) / np.linalg.norm(head - rear)
    actor, other = np.array(pair) @ [[x, -y], [y, x]]
    _draw_earlier(ax, animal, actor[:-1], ACTOR)
    _draw_earlier(ax, animal, other[:-1], RECIPIENT)
    _draw_animal(ax, animal, other[-1], RECIPIENT)
    _draw_animal(ax, animal, actor[-1], ACTOR)
    # The keypoints of the other animal shine through the actor.
    _draw_keypoints(ax, animal, other[-1], RECIPIENT, alpha=0.3)
    named = [(names[0], actor[-1], ACTOR), (names[1], other[-1], RECIPIENT)]
    _write_names(ax, animal, named)


def timeline(
    animal: Animal,
    rows: Mapping[str, Element | Mapping[int | str, Element]],
    timestamps_per_second: float,
) -> None:
    """Draw the annotated and predicted intervals of each behavior, and its probability.

    The annotated intervals are in the upper half of a row and the predicted ones in the
    lower half. The line is the probability, from 0 at the bottom to 1 at the top. A
    gray band marks the annotated time. Outside of it, the line is pale. Predictions
    that are entirely outside are pale too.

    Args:
        animal: The module with the colors of the behaviors.
        rows: The behaviors, each with the individual or dyad to show. To show several
            of them, map the label of each row to its individual or dyad.
        timestamps_per_second: Number of timestamps in one second.
    """
    blocks = {
        name: shown if isinstance(shown, Mapping) else {"": shown}
        for name, shown in rows.items()
    }
    labels = [str(label) for block in blocks.values() for label in block]
    with plt.rc_context(STYLE):
        # In inches: the height of a row, the space between the rows of a behavior, the
        # width of the names, and the space for the labels beside them
        height, space = (0.21, 0.02) if any(labels) else (0.42, 0)
        box, column = 1.16, GAP + max(map(_label_width, labels))
        heights = [len(block) * (height + space) - space for block in blocks.values()]
        total = sum(heights) + GAP * (len(heights) - 1)
        left = box + column
        width = WIDTH - left - 0.13  # with room for the last number of the time axis
        ax = _add_axes(_figure(total + 0.61), left, 0.4, width, total)
        top, centers = 0.0, []
        for (name, block), length in zip(blocks.items(), heights):
            middle = top + length / 2
            _write_behavior(ax, animal, name, "left", middle, (length, box), gap=column)
            for element in block.values():
                _draw_row(ax, name, element, timestamps_per_second, top, height)
                centers.append(top + height / 2)
                top += height + space
            top += GAP - space
        ax.set_yticks(centers, labels)
        ax.tick_params("y", length=0, pad=72 * GAP)
        ax.set_xlabel("time (seconds)")
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, ax.dataLim.x1)
        ax.set_ylim(total, 0)
        _write_legend(ax, left)
        plt.show()


def confusion_matrices(
    animal: Animal,
    counts: Sequence[tuple[Sequence[str], NDArray[np.uint64], NDArray[np.uint64]]],
) -> None:
    """Draw the counts of annotated intervals beside those of predicted intervals.

    The shade of a cell and its first number are the share of the row. The number in
    parentheses is the count.

    Args:
        animal: The module with the colors of the categories.
        counts: The categories, the counts of the annotated intervals and those of the
            predicted intervals, for each target.
    """
    with plt.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 9}):
        # In inches: the names and the labels of a matrix, the space between two
        # matrices, and the additional space between two targets
        margin, space, between = 0.53, 0.19, 0.12
        width = WIDTH + space - between * (len(counts) - 1)
        side = width / (2 * len(counts)) - margin - space
        cell = (side + GAP) / max(len(names) for names, _, _ in counts)
        fig, left = _figure(margin + side), margin
        for names, annotated, predicted in counts:
            for matrix, row, column in (
                (annotated, "annotated", "predicted"),
                (predicted, "predicted", "annotated"),
            ):
                size = len(names) * cell - GAP
                ax = _add_axes(fig, left, margin, size, size)
                _draw_matrix(ax, animal, names, matrix, cell)
                pad = 72 * (GAP + BOX + GAP)  # points, beyond the names
                ax.set_ylabel(f"{row} intervals", labelpad=pad)
                ax.set_xlabel(f"{column} category", labelpad=pad)
                left += side + space + margin
            left += between
        plt.show()


def _draw_row(
    ax: Axes,
    name: str,
    element: Element,
    timestamps_per_second: float,
    top: float,
    height: float,
) -> None:
    """Draw the intervals and the probability of one behavior."""
    predicted = _select(element.predictions, name)
    known = _select(element.predictions_with_true_category(), name)
    # The upper edge and the height of the bars, as parts of the height of the row
    upper, lower = (1 / 21, 9 / 21), (11 / 21, 9 / 21)
    bars = [
        ("annotated time", element.annotations.merge(), (0, 1)),
        ("annotated", _select(element.annotations, name), upper),
        ("predicted", known, lower),
    ]
    if len(known) < len(predicted):
        # All predictions go below, and the known ones cover their pale copy.
        bars.insert(0, ("predicted outside the annotated time", predicted, lower))
    for label, table, (y, size) in bars:
        start = table.start / timestamps_per_second
        width = (table.stop + 1) / timestamps_per_second - start
        # The edge keeps short intervals visible. The band ends with the box.
        ax.broken_barh(
            list(zip(start, width)),
            (top + y * height, size * height),
            color=TIMELINE[label],
            linewidth=0 if label == "annotated time" else 0.5,
            label=label,
        )
    category = element.prediction_category_config.categories.index(name)
    time = element.trajectory.timestamps() / timestamps_per_second
    line = top + height * (1 - element.y_proba[:, category])
    for label, color, where in (
        (None, PALE_INK, ~element.labeled),
        ("probability", TIMELINE["probability"], element.labeled),
    ):
        # The line does not have a point where the value is NaN.
        y = np.where(where, line, np.nan)
        ax.plot(
            time,
            y,
            color=color,
            linewidth=0.4,
            solid_capstyle="butt",
            clip_on=False,  # half of the line is outside the axes at 0 and at 1
            label=label,
        )


def _draw_matrix(
    ax: Axes,
    animal: Animal,
    names: Sequence[str],
    matrix: NDArray[np.uint64],
    cell: float,
) -> None:
    """Draw one confusion matrix with cells of this size in inches."""
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    size = 1 - GAP / cell
    for (y, x), share in np.ndenumerate(shares):
        corner = x - size / 2, y - size / 2
        gray = str(1 - 0.75 * share)  # from white for 0 to dark gray for 1
        ax.add_patch(Rectangle(corner, size, size, color=gray, linewidth=0))
        # Each number has a contrast of at least 4.5:1 to its cell.
        ink = "white" if share > 0.715 else "black" if matrix[y, x] else "0.45"
        text = f"{share:.2f}\n({matrix[y, x]})"
        ax.text(x, y, text, color=ink, fontsize=7.5, ha="center", va="center")
    for i, name in enumerate(names):
        _write_behavior(ax, animal, name, "below", i, (size, BOX), "\n")
        _write_behavior(ax, animal, name, "left", i, (size, BOX), "\n", rotation=90)
    start, stop = -size / 2, len(names) - 1 + size / 2
    ax.set(xticks=[], yticks=[], xlim=(start, stop), ylim=(stop, start))
    ax.spines[:].set_visible(False)


def _figure(height: float) -> Figure:
    """Return an empty figure with the width of the page."""
    fig = plt.figure(figsize=(WIDTH, height))
    # Jupyter cuts off empty margins, and the figures would have different widths.
    fig.patch.set_in_layout(True)
    return fig


def _add_axes(
    fig: Figure, left: float, bottom: float, width: float, height: float
) -> Axes:
    """Add axes at this position in inches, without an automatic layout."""
    fig.set_layout_engine("none")
    total = fig.get_figheight()
    return fig.add_axes((left / WIDTH, bottom / total, width / WIDTH, height / total))


def _show_part(ax: Axes, width: float, height: float) -> None:
    """Show the plane around the drawing, with y pointing down."""
    x, y = ax.dataLim.get_points().mean(axis=0)
    ax.set_xlim(x - width / 2, x + width / 2)
    ax.set_ylim(y + height / 2, y - height / 2)
    ax.set_aspect("equal")
    ax.axis("off")


def _finish(
    axes: Sequence[Axes],
    columns: int,
    animal: Animal,
    titles: Sequence[str],
    scale_bar: tuple[float, str],
) -> None:
    """Show the drawings at one scale, below their behaviors and above a scale bar."""
    fig, rows = plt.gcf(), math.ceil(len(axes) / columns)
    width, height = MARGIN * np.max([ax.dataLim.size for ax in axes], axis=0)
    for ax in axes:
        _show_part(ax, width, height)
    fig.set_figheight(20)  # The width decides the scale.
    fig.draw_without_rendering()  # The axes and the names get their places.
    inch = width / axes[0].get_window_extent().width * fig.dpi
    drawings = [_extent(ax) for ax in axes]
    height = max(drawing.height for drawing in drawings) + 0.25 * inch
    fig.set_figheight(rows * (height / inch + 0.24 + GAP))
    for ax, title, drawing in zip(axes, titles, drawings):
        ax.set_ylim(drawing.y0 + height, drawing.y0)
        behaviors = title.split(" and ")
        for i, behavior in enumerate(behaviors):
            shift = (1.2 + GAP) * inch * (i - (len(behaviors) - 1) / 2)
            x = sum(ax.get_xlim()) / 2 + shift
            _write_behavior(ax, animal, behavior, "above", x, (1.2 * inch, 0.24))
    _draw_scale_bar(axes[columns * (rows - 1)], *scale_bar)
    plt.show()


def _extent(ax: Axes) -> Bbox:
    """Return the part of the plane that a drawing and its names cover."""
    plane = ax.transData.inverted()
    names = [text.get_window_extent().transformed(plane) for text in ax.texts]
    return Bbox.union([ax.dataLim, *names])


def _write_behavior(
    ax: Axes,
    animal: Animal,
    name: str,
    side: Literal["above", "below", "left"],
    position: float,
    size: tuple[float, float],
    space: str = " ",
    rotation: float = 0,
    gap: float = GAP,
) -> None:
    """Write the name of a behavior in a box of its color, next to the axes.

    ``position`` is the center of the box along this side of the axes, and ``size`` is
    its length along the side, both in data coordinates, and its thickness in inches.
    ``gap`` is the distance from the axes in inches.
    """
    length, thickness = size
    inches = _inches(ax, 1 if side == "above" else 0)
    along = position - length / 2, length
    across = gap if side == "above" else -gap - thickness, thickness
    if side == "left":
        transform = blended_transform_factory(inches, ax.transData)
        (x, width), (y, height) = across, along
    else:
        transform = blended_transform_factory(ax.transData, inches)
        (x, width), (y, height) = along, across
    color = animal.COLORS[name]
    fill = _shade(color, 0.5)
    box = Rectangle((x, y), width, height, color=fill, linewidth=0, clip_on=False)
    box.set_transform(transform)
    ax.add_patch(box)
    text = ax.text(x + width / 2, y + height / 2, name.replace("_", space))
    text.set(ha="center", va="center", rotation=rotation, transform=transform)
    text.set_color(_darken(color, fill))


def _inches(ax: Axes, y: float) -> Transform:
    """Return coordinates in inches from the lower (0) or the upper (1) left corner."""
    corner = ScaledTranslation(0, y, BboxTransformTo(ax.bbox))
    return plt.gcf().dpi_scale_trans + corner


def _draw_scale_bar(ax: Axes, length: float, unit: str) -> None:
    """Draw a scale bar in the lower left corner."""
    x, y = ax.get_xlim()[0], ax.get_ylim()[0]
    ax.hlines(y, x, x + length, color=INK, linewidth=2, clip_on=False)
    ax.annotate(f"{length} {unit}", (x, y), (0, 4), textcoords="offset points")


def _label_width(label: str) -> float:
    """Return the space in inches for the label of a row and the gap beside it."""
    return TextPath((0, 0), label).get_extents().x1 / 72 + GAP if label else 0


def _write_legend(ax: Axes, left: float) -> None:
    """Explain a timeline above it, this many inches left of the axes."""
    handles, labels = ax.get_legend_handles_labels()
    drawn = dict(zip(labels, handles))
    ax.legend(
        handles=[drawn[label] for label in TIMELINE if label in drawn],
        loc="lower left",
        bbox_to_anchor=(-left, 2 * GAP),
        bbox_transform=_inches(ax, 1),
        borderaxespad=0,
        borderpad=0,
        handlelength=1,
        ncols=len(TIMELINE),
        frameon=False,
    )


def _draw_animal(ax: Axes, animal: Animal, pose: Points, color: str) -> None:
    """Draw the shapes and the keypoints of an animal."""
    for shade, shape in _shapes(animal, pose):
        face = _shade(color, shade) if shade else "none"  # wings
        contour = _shade(color, 0.85) if shade <= 0.5 else "none"
        patch = PathPatch(shape, fc=face, ec=contour, linewidth=0.8, clip_on=False)
        ax.add_patch(patch)
    _draw_keypoints(ax, animal, pose, color)


def _draw_keypoints(
    ax: Axes, animal: Animal, pose: Points, color: str, alpha: float = 1
) -> None:
    """Draw the keypoints and the lines between them."""
    names, color = list(animal.POSE), _darken(color)
    # Shapes have the zorder 1 too, and an animal that is drawn later covers both.
    for line in animal.LINES:
        points = pose[[names.index(name) for name in line]]
        ax.plot(*points.T, color=color, alpha=alpha, zorder=1)
    ax.plot(*pose.T, "o", color=color, markeredgecolor="white", alpha=alpha, zorder=1)


def _draw_earlier(ax: Axes, animal: Animal, poses: Points, color: str) -> None:
    """Draw the body at earlier timestamps, the oldest one with the lowest opacity."""
    for i, pose in enumerate(poses):
        # Leave out the eyes, stripes, wings, ears, fins and tails.
        body = [shape for shade, shape in _shapes(animal, pose) if 0.4 <= shade <= 0.5]
        # As one path, the shapes have the same opacity where they overlap.
        path = Path.make_compound_path(*body)
        ax.add_patch(PathPatch(path, color=color, alpha=0.22 + 0.13 * i, linewidth=0))


def _draw_path(ax: Axes, dots: Points, color: str, point: float) -> None:
    """Draw a dot at each position of an animal, and a smooth curve to connect them.

    ``dots`` starts with the newest position. ``point`` is the length of one point
    (1/72 inch) in the units of the tracks.
    """
    radius = np.linspace(2.7, 1, len(dots)) * point
    width = np.linspace(2.6, 0.5, len(dots)) * point
    gap = 1.2 * point
    shapes: list[Patch] = [Circle((x, y), r) for (x, y), r in zip(dots, radius)]

    # Dots without a gap between them would bend the curve sharply. It goes through
    # their mean position instead.
    groups = [[0]]
    for i in range(1, len(dots)):
        first, center = groups[-1][0], dots[groups[-1]].mean(axis=0)
        if np.linalg.norm(dots[i] - center) < radius[first] + radius[i] + gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    if len(groups) > 1:
        nodes = np.array([dots[group].mean(axis=0) for group in groups])
        # With the square root, the curve bulges less between distant dots.
        distances = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        at = np.append(0, np.cumsum(np.sqrt(distances)))
        fine = np.linspace(0, at[-1], 60 * len(at))
        curve = make_interp_spline(at, nodes, k=min(3, len(at) - 1))(fine)
        widths = np.interp(fine, at, [width[group].mean() for group in groups])
        # The edges are half the width to the left and to the right of the curve.
        x, y = np.gradient(curve, axis=0).T
        side = (np.stack([y, -x]) / np.hypot(x, y) * widths / 2).T
        to_dots = np.linalg.norm(curve[:, None] - dots, axis=2)
        hidden = (to_dots < radius + gap).any(axis=1)
        # Each stretch of the curve between two dots is one polygon. A stretch that is
        # shorter than it is wide would look like a line across the path.
        for part in np.ma.clump_unmasked(np.ma.array(fine, mask=hidden)):
            if np.linalg.norm(curve[part][-1] - curve[part][0]) > widths[part][0]:
                edges = (curve + side)[part], (curve - side)[part][::-1]
                shapes.append(Polygon(np.concatenate(edges)))
    for shape in shapes:
        shape.set(color=_shade(color, 0.85), alpha=0.5, linewidth=0, zorder=0)
        ax.add_patch(shape)


def _write_names(
    ax: Axes,
    animal: Animal,
    named: Sequence[tuple[str, Points, str]],
    paths: Sequence[Points] = (),
) -> None:
    """Write the names of the upper animals above them, and the others below.

    ``named`` contains the name, the pose and the color of each animal. ``paths`` starts
    with their paths, followed by those of the other animals. A name points away from
    the path of its animal, and changes to the other side of the animal where it would
    cover a path.
    """
    middle = np.mean([pose[:, 1] for _, pose, _ in named])
    for i, (name, pose, color) in enumerate(named):
        outline = [shape.vertices for _, shape in _shapes(animal, pose)]
        y = np.concatenate(outline)[:, 1]
        x = pose[:, 0].mean()
        above, align = pose[:, 1].mean() < middle, "center"
        if paths:
            align = "left" if paths[i][0, 0] < x else "right"
            # The paths in inches from the corner of the name at the animal
            points = np.concatenate(paths) - (x, y.min() if above else y.max())
            points *= (1 if align == "left" else -1, -1 if above else 1)
            points *= WIDTH / ax.dataLim.width
            covered = (0 < points) & (points < (0.08 * len(name), 0.25))
            above ^= covered.all(axis=1).any()
        ax.annotate(
            name,
            (x, y.min() if above else y.max()),
            (0, 6 if above else -6),
            textcoords="offset points",
            ha=align,
            va="bottom" if above else "top",
            color=_darken(color),
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
            in_layout=False,  # Long names do not make the columns uneven.
        )


def _shapes(animal: Animal, pose: Points) -> Iterator[tuple[float, Path]]:
    """Move the shapes of an animal to a pose, and return them with their shades.

    With points as complex numbers ``z = x + iy``, the function ``a * z + b`` turns,
    scales and shifts a shape, and ``c * z**2`` bends it. ``np.polyfit`` finds the
    factors that move the keypoints of the drawing to those of the pose.
    """
    names = list(animal.POSE)
    drawn, posed = _complex(list(animal.POSE.values())), _complex(pose)
    for keypoints, shade, outline in animal.SHAPES.values():
        left = _complex(outline)
        right = left.conj()  # the mirror image
        if left[0].imag == left[-1].imag == 0:
            sides = {"left": np.append(left, right[-2:0:-1])}
        else:
            sides = {"left": left, "right": right}
        for side, points in sides.items():
            at = [names.index(name.replace("left", side)) for name in keypoints]
            move = np.polyfit(drawn[at], posed[at], deg=min(len(at) - 1, 2))
            yield shade, _smooth(np.polyval(move, points))


def _smooth(points: Complex) -> Path:
    """Return the smooth closed curve with these control points."""
    middles = (points + np.roll(points, -1)) / 2
    curve: Complex = np.append(middles[-1], np.stack([points, middles], axis=1))
    codes = [Path.MOVETO] + [Path.CURVE3] * (len(curve) - 1)
    return Path(np.stack([curve.real, curve.imag], axis=1), codes)


def _complex(points: Points | Sequence[Position]) -> Complex:
    """Return each point as one number, ``x + iy``."""
    x, y = np.array(points, dtype=np.float64).T
    return x + 1j * y


def _shade(color: str, shade: float) -> str:
    """Return white for the shade 0, the color at half strength for 0.5, and its dark
    shade for 1. Large areas such as bodies and boxes have the shade 0.5."""
    half = [(1 + channel) / 2 for channel in to_rgb(color)]
    channels = zip(to_rgb("white"), half, to_rgb(_darken(color)))
    red, green, blue = (float(np.interp(shade, [0, 0.5, 1], c)) for c in channels)
    return to_hex((red, green, blue))


def _darken(color: str, ground: str = "white") -> str:
    """Darken a color until its contrast to the ground is 6:1.

    The hue and the saturation stay the same. Text needs a contrast of 4.5:1, see
    https://www.w3.org/TR/WCAG22/#contrast-minimum.
    """
    hue, lightness, saturation = rgb_to_hls(*to_rgb(color))
    while (_luminance(ground) + 0.05) / (_luminance(color) + 0.05) < 6:
        lightness -= 0.01
        color = to_hex(hls_to_rgb(hue, lightness, saturation))
    return color


def _luminance(color: str) -> float:
    """Return the relative luminance as WCAG defines it."""
    parts = np.array(to_rgb(color))
    linear = np.where(parts <= 0.04045, parts / 12.92, ((parts + 0.055) / 1.055) ** 2.4)
    return float(linear @ [0.2126, 0.7152, 0.0722])


def _select(table: QuantizedIntervalTable, category: str) -> QuantizedIntervalTable:
    """Return the intervals of one category."""
    code = cast(CategoricalDType, table.dtype_for("category")).encode(category)
    return table.select_mask(table.column("category") == code)
