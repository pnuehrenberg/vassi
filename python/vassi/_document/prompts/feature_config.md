# Writing a feature-extraction config file

Write a config file that lists the features to compute from your tracks, for example
distances, speeds and angles.

The example is an arena with three rats, each tracked with nine keypoints. Its features
describe one rat (the actor) in relation to another (the recipient), to the four corners
and the walls of the arena, and to a food source and a shelter. They are chosen for
behaviors such as attacking the recipient, fleeing from it, defending the shelter, or
joining the recipient at the food.

The arrays that a config reads are called sources, and each has a name. Here they are
the keypoints of the actor and of the recipient, and the landmarks of the arena. An
expression describes how features are computed from the sources. It does not contain
data. For example, `distance(Point("actor", rat), food, cross=True)` stands for the
distances from all keypoints of the actor to the food. The method `.compile()` turns an
expression into a kernel, the object that computes the features from your arrays.

A config file has the syntax of Python, but Python does not run it.
`vassi.postural_features.load_config` reads the text and returns the kernel. Only a part
of the syntax is allowed (see "Allowed syntax").

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the package: sources, layouts, loading and checking a config
vassi document vassi.postural_features --index

# list the feature functions
vassi document vassi.postural_features.common --index

# list the temporal expressions. The module has six classes, too many for one command.
vassi document vassi.postural_features.expressions.temporal.Point \
  vassi.postural_features.expressions.temporal.ShiftedPoint \
  vassi.postural_features.expressions.temporal.Vector --index

vassi document vassi.postural_features.expressions.temporal.ShiftedVector \
  vassi.postural_features.expressions.temporal.Scalar \
  vassi.postural_features.expressions.temporal.ShiftedScalar --index

# list the static expressions
vassi document vassi.postural_features.expressions.static --index

# the distance, speed and angle features, in full
vassi document vassi.postural_features.common.distance \
  vassi.postural_features.common.segment_distance \
  vassi.postural_features.common.speed \
  vassi.postural_features.common.angle \
  vassi.postural_features.common.alignment \
  vassi.postural_features.common.target_angles

# the remaining feature functions, in full
vassi document vassi.postural_features.common.angular_speed \
  vassi.postural_features.common.projected_velocity \
  vassi.postural_features.common.gradient \
  vassi.postural_features.common.segment

# the temporal point for the keypoints of an animal, in full
vassi document vassi.postural_features.expressions.temporal.Point

# the static point for landmarks, in full
vassi document vassi.postural_features.expressions.static.StaticPoint

# loading a config, and checking it without compiling, in full
vassi document vassi.postural_features.load_config \
  vassi.postural_features.validate_config
```

The `--index` listings show which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

## The task prompt

> I have three rats in an arena, all tracked with 9 keypoints (snout, both ears,
> neck, both hips, tail base, tail mid, tail tip). Write a kernel config file
> that computes many relevant spatiotemporal features (between paired rats,
> directional dyads actor->target), and also in relation to the arena (its four
> corners are not perfectly aligned with the video, and sometimes arbitrarily
> rotated), the arena walls, and a food source and a shelter (both located in
> the arena). Use features such as keypoint movement, speed, body angles, angles
> between rats, movement towards the target, etc, that could describe behaviors
> such as "attacking target", "fleeing from target", "defending shelter",
> "joining target at food source", "investigating target".
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open.
<!-- /agent-only -->
Settle these points before you write the config. If the keypoints or landmarks are in
another order than in the data, the features are wrong without an error. If you assume a
wrong time between two timestamps, the windows are longer or shorter than you planned.

- **Keypoints.** The names of the keypoints and their order in the tracking data. The
  `Layout` of the config lists them in the same order.
- **Timestep and windows.** Speeds and other changes over time are computed over a
  window, an odd number of timestamps centered on the current one. The time between two
  timestamps determines how long a window lasts. At 25 timestamps per second, a window
  of 13 timestamps spans 12 timesteps, or 0.48 seconds.
- **Start and end of a session.** A window does not fit at the first and last
  timestamps. `fill="edge"` uses the value of the nearest timestamp with a complete
  window there, and a number such as `fill=0.0` sets the value itself.
- **Pairs of keypoints.** A feature of two sets of points can compare the first point
  with the first, the second with the second and so on (`cross=False`), or every point
  of one set with every point of the other (`cross=True`).
- **Components of a velocity.** A velocity relative to a direction is a vector. Keep
  both components (`.flatten()`) or only the length (`.magnitude()`).
- **Sources.** List the sources that change over time, here `actor` and `recipient`, and
  the static ones, here `corners`, `food` and `shelter`. Write down the number and the
  order of the points of each source.
- **Shape of the arena.** Four corners describe a rectangular arena. A Y-maze, a
  circular tank or an irregular enclosure needs other landmarks, for example the ends of
  the arms and the junction, the points along the wall, or the center and the radius of
  the tank.
- **Directions of a dyad.** A dataset of dyads computes the features for both directions
  of a pair, once with each animal as the actor. Write them for one actor and one
  recipient, and do not repeat them for the other direction. If you call the kernel
  yourself and only once per pair, the config has to contain both directions.
- **Behaviors.** List the behaviors that the features should describe. The choice of the
  features depends on them.

Check at the end that the config has features for each behavior on your list, for each
landmark, and for each relation between the animals or to the arena.
<!-- agent-only -->
This applies to everything that the request mentions. If no symbol fits a requirement,
ask the user about it. Do not leave it out without saying so.
<!-- /agent-only -->

## A complete config file

The code blocks of the seven steps are one file. Copy them, one after the other, into
`arena_config.py`, the name that the next guides use. "Parts of the config" explains the
functions.

The config compiles to a kernel with 151 features. Its temporal sources are `actor` and
`recipient`, and its static sources `corners`, `food` and `shelter`.

### 1. Imports

A config file starts with all of its imports:

```python
from vassi.postural_features import Layout, concatenate
from vassi.postural_features.common import (
    alignment,
    angle,
    angular_speed,
    distance,
    gradient,
    projected_velocity,
    segment,
    segment_distance,
    speed,
    target_angles,
)
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import Point
```

### 2. Keypoints and directions of the body (`Layout`, `segment`)

The `Layout` names the nine keypoints in the order of the tracking data. Both rats have
the same one.

```python
rat = (
    Layout()
    .entry("snout")
    .entry("left_ear")
    .entry("right_ear")
    .entry("neck")
    .entry("left_hip")
    .entry("right_hip")
    .entry("tail_base")
    .entry("tail_mid")
    .entry("tail_tip")
)
actor = Point("actor", rat)
recipient = Point("recipient", rat)
```

The trunk of a rat points from `tail_base` to `neck`, and its head from `neck` to
`snout`. Several features below use these directions.

```python
actor_trunk = segment(actor.select(["tail_base"]), actor.select(["neck"]), cross=False)
actor_head = segment(actor.select(["neck"]), actor.select(["snout"]), cross=False)
recipient_trunk = segment(
    recipient.select(["tail_base"]), recipient.select(["neck"]), cross=False
)
```

### 3. Landmarks (`StaticPoint`)

Each wall runs from one corner of the arena to the next, and the last one from corner 3
back to corner 0. The food and the shelter are one point each.

```python
corners = StaticPoint("corners", 4)  # in order around the arena
walls = segment(corners.select([0, 1, 2, 3]), corners.select([1, 2, 3, 0]), cross=False)
food = StaticPoint("food", 1)
shelter = StaticPoint("shelter", 1)
```

### 4. Movement and posture of the actor

The features of this step read only `actor`. The first ones are the speeds of three
keypoints, each over three windows. `windows` lists the sizes of the windows in
timestamps, with the negative sign that "Changes over time" explains.

```python
windows = [-5, -15, -31]

keypoint_speed = speed(
    actor.select(["snout", "neck", "tail_base"]),
    windows=windows,
    fill="edge",
    cross=True,
)
```

The velocity of the neck is relative to the trunk. Its component x is positive for a
movement forward. The component y is the velocity sideways, here without the sign for
left or right.

```python
locomotion_velocity = projected_velocity(
    actor.select(["neck"]),
    actor_trunk,
    windows=windows,
    fill="edge",
    cross=True,
).absolute(indices=[1], dim=1)
```

The next feature is how fast the trunk turns, without the direction of the turn:

```python
trunk_turn_speed = angular_speed(
    actor_trunk,
    windows=windows,
    fill="edge",
    cross=True,
).define("actor_trunk_turn_speed")
```

The angle from the trunk to the head describes the posture, with a sign for the side. A
second feature is how fast this angle changes.

```python
head_trunk_angle = angle(actor_trunk, actor_head, cross=False)
head_trunk_angle_speed = (
    gradient(
        head_trunk_angle,
        "wrapped_diff",
        windows=windows,
        fill="edge",
        cross=True,
    )
    .absolute()
    .define("actor_head_trunk_angle_speed")
)
```

### 5. Actor and recipient

The distances are those between all pairs of a keypoint of the actor and a keypoint of
the recipient:

```python
dyad_distance = distance(actor, recipient, cross=True)
```

Angles and an alignment describe how the rats are oriented to each other. The angles are
those from the head of the actor to each keypoint of the recipient, where 0 is straight
ahead. The alignment of the trunks is 1 for the same direction and -1 for opposite ones.

```python
recipient_angle = (
    target_angles(actor_head, recipient, cross=True)
    .absolute()
    .define("actor_head_to_recipient_angle")
)

trunk_alignment = alignment(actor_trunk, recipient_trunk, cross=True).define(
    "actor_recipient_trunk_alignment"
)
```

The last features of the dyad are the velocities of the snout of the actor relative to
three keypoints of the recipient. The component x is positive for an approach, and y is
again without its sign.

```python
approach_velocity = projected_velocity(
    actor.select(["snout"]),
    segment(
        actor.select(["snout"]),
        recipient.select(["snout", "neck", "tail_base"]),
        cross=True,
    ),
    windows=windows,
    fill="edge",
    cross=True,
).absolute(indices=[1], dim=1)
```

### 6. Actor and arena

The distances to the arena are those from the neck of the actor to each wall, and from
its snout to the food and to the shelter:

```python
wall_distance = segment_distance(actor.select(["neck"]), walls, cross=True).define(
    "actor_neck_wall_distance"
)
food_distance = distance(actor.select(["snout"]), food, cross=True)
shelter_distance = distance(actor.select(["snout"]), shelter, cross=True)
```

The angles from the head of the actor to the food and to the shelter are computed like
those to the recipient:

```python
food_angle = (
    target_angles(actor_head, food, cross=True)
    .absolute()
    .define("actor_head_to_food_angle")
)
shelter_angle = (
    target_angles(actor_head, shelter, cross=True)
    .absolute()
    .define("actor_head_to_shelter_angle")
)
```

The velocities of the snout toward the food and the shelter also follow the example of
the recipient:

```python
food_approach_velocity = projected_velocity(
    actor.select(["snout"]),
    segment(actor.select(["snout"]), food, cross=False),
    windows=windows,
    fill="edge",
    cross=True,
).absolute(indices=[1], dim=1)
shelter_approach_velocity = projected_velocity(
    actor.select(["snout"]),
    segment(actor.select(["snout"]), shelter, cross=False),
    windows=windows,
    fill="edge",
    cross=True,
).absolute(indices=[1], dim=1)
```

### 7. Kernel with all features (`concatenate`, `compile`)

The last statement of the file joins all features and compiles them to one kernel. "One
list of features" explains `.flatten()`.

```python
arena_kernel = concatenate(
    [
        keypoint_speed,
        locomotion_velocity.flatten().define("actor_locomotion_velocity"),
        trunk_turn_speed,
        head_trunk_angle.define("actor_head_trunk_angle"),
        head_trunk_angle_speed,
        dyad_distance,
        recipient_angle,
        trunk_alignment,
        approach_velocity.flatten().define("actor_recipient_approach_velocity"),
        wall_distance,
        food_distance,
        shelter_distance,
        food_angle,
        shelter_angle,
        food_approach_velocity.flatten().define("actor_food_approach_velocity"),
        shelter_approach_velocity.flatten().define("actor_shelter_approach_velocity"),
    ]
).compile()
```

Check the finished file with `validate_config`, as described in "Names of the features".
It has 151 features.

## Parts of the config

### Sources and names of keypoints (`Point`, `StaticPoint`, `Layout`)

`Point("actor", rat)` stands for the keypoints of the source `actor`, an array of the
shape `(timestamps, 9, 2)` with x and y on the last axis. `StaticPoint("corners", 4)`
stands for four points that are the same at every timestamp, an array of the shape
`(4, 2)`. You pass the arrays to the finished kernel, under the same names. Distances
have the unit of your coordinates, for example pixels.

A `Layout` names the points of a source in the order of the array. With it, `.select`
takes names, as in `.select(["snout", "neck"])`. Without it, `.select` takes positions,
counted from 0. In that case, describe the order in a comment, as for the corners. If
each landmark has a meaning, such as the arms of a maze, give them a `Layout` too.

### Directions (`segment`)

`segment(a, b, cross=False)` is a line from the point `a` to the point `b`, for example
a wall or the trunk of a rat. `angle`, `alignment`, `target_angles`, `angular_speed`,
`projected_velocity` and `segment_distance` accept a segment. Assign a segment that you
need several times to a variable, as with `actor_trunk`. The segment itself is not
a feature. `.magnitude()` returns its length, and `.direction()` a vector of length 1.

Define every direction by keypoints or landmarks, as in the example. If you use the x
or y axis of the image, the features change when the camera or the arena is rotated.

Angles are in radians, from -pi to pi. The sign gives the side of the turn from the
first direction to the second one, or to the target point. If y points down, as in image
coordinates, a positive angle is a clockwise turn. `.absolute()` removes the sign.

### Changes over time (`speed`, `projected_velocity`, `angular_speed`, `gradient`)

These functions compare the two ends of a window that is centered on the current
timestamp. For the size -5, these are two timestamps before and two timestamps after it.
The change is divided by the four timesteps between them, which gives a rate per
timestamp. For a rate per second, multiply it by the number of timestamps per second,
for example with `.multiply(25.0)`. `fill="edge"` cannot fill anything if a session is
shorter than the window. All values are then NaN.

The sign of the size sets the direction of time. With a negative size, as in the
example, a movement toward the food gives a positive velocity. A positive size reverses
the sign of the result. `speed` and `angular_speed` give the same values for both.

- `speed` computes how fast a point moves.
- `projected_velocity` computes the velocity relative to a direction. The result is a
  vector, with x along the direction and y perpendicular to it. In the example,
  `.absolute(indices=[1], dim=1)` removes the sign of y, which distinguishes left from
  right.
- `angular_speed` computes how fast a segment turns.
- `gradient` computes the change of any other feature. Use the metric `"diff"` for a
  distance and `"wrapped_diff"` for an angle. An angle can jump from pi to -pi during a
  small turn, and `"wrapped_diff"` corrects the difference for this jump.

### Pairs of points (`cross`)

A single call computes many features, and a separate expression for each pair of
keypoints is not necessary. With `cross=True`, every point of the first argument is
combined with every point of the second, or with every window. `dyad_distance` has
9 * 9 = 81 features, and `keypoint_speed` has 9, one for each of three keypoints and
three windows. With `cross=False`, the first point is combined with the first, the
second with the second, and so on, as for `walls`. A single point is then combined with
every point of the other argument.

### Names of the features (`define`)

Each feature has an automatic name with the function and its inputs, such as
`speed(actor.snout.dt(4))`. Here `dt(4)` is the time between the two ends of the
window. `.define("actor_head_trunk_angle")` replaces the name of the function, and the
inputs in parentheses stay. You do not have to define names. They help where the
automatic name is hard to read, such as
`gradient(actor.tail_base.t(+2), actor.neck.t(+2), actor.snout.t(+2), +3 more)`.
Automatic names also do not show `.absolute()`. In the example, only the speeds and the
distances between two points keep their automatic names, as in
`distance(<actor.snout, recipient.neck>)`. End a name with the quantity, for example
`_distance` or `_angle`. Otherwise you cannot tell a distance from an angle between the
same two points.

`vassi.postural_features.validate_config(Path("arena_config.py"))`, with `Path` from
`pathlib`, describes the kernel without compiling it. Its attributes `names`,
`num_features`, `required_sources` and `required_static_sources` show whether the config
computes the features that you planned.

### One list of features (`concatenate`)

`concatenate` joins expressions that have one value per feature, called scalars.
`projected_velocity` and `velocity` return vectors. `.flatten()` turns them into two
scalars, x and y, and `.magnitude()` into their length. Put all expressions into one
list. The method `a.concatenate(b)` joins only two of them.

### Allowed syntax

A config file can contain the following parts. The overview of `vassi.postural_features`
has the complete list.

- **Comments**, and a docstring at the start of the file.
- **Imports** of the form `from ... import`, before the other statements and without `as`
  or `*`. `Layout` and `concatenate` are in `vassi.postural_features`, the feature functions
  in `vassi.postural_features.common`, `Point`, `Vector` and `Scalar` in
  `vassi.postural_features.expressions.temporal`, and `StaticPoint`, `StaticVector` and
  `StaticScalar` in `vassi.postural_features.expressions.static`.
- **Assignments** of the form `name = value`. A value is a number, a string, `True`,
  `False`, `None`, a list, another variable, or the result of a call or a property. The
  name cannot be one that a config can import, such as `speed`.
- **Calls** of the imported functions and classes, and of the methods of expressions,
  segments and layouts. One of them, and only one, is `.compile()`.

Loops, `def`, comprehensions, `+=`, tuples, operators such as `*` and indexing such as
`x[0]` raise an error. Expressions have methods in place of the operators, for example
`.add`. Write `cross=True` or `cross=False` directly, because `cross` does not accept a
variable.

## Mistakes to avoid

### Wrong results without an error

- **Keypoints or landmarks in another order than in the data.** The names in the
  `Layout` then stand for other keypoints. If the corners are not in order around the
  arena, some of the walls run diagonally through it.
- **A distance or segment from a point to itself.** The distance is 0 at every
  timestamp, and so is its change. The segment has the length 0, and its direction is NaN.
  Use `speed` for the movement of a single point.
- **A rate made from `shift` and `divide_dt`.** `.shift([-2], cross=True).divide_dt()`
  on a distance divides the distance of two timestamps earlier by 2. This is not the
  change of the distance. The distance from a point to its shifted copy, divided by the
  time, is a speed, but its window ends at the current timestamp and is not centered on
  it. Use `speed`, `projected_velocity`, `angular_speed` or `gradient`.
- **A temporal source in a config that should be static.** One `Point`, `Vector` or
  `Scalar` is enough to make the kernel temporal. Its output then has a row for each
  timestamp. Declare landmarks with `StaticPoint`.

### Errors

`load_config` raises these errors. Most messages start with the file and the line, for
example `ConfigError in "arena_config.py" at line 9:`. The entries below leave this part
out.

- **`ValueError: augmented assignments (+=, -=, etc.) are not allowed in config files`.**
  Write all features into one list. The messages for `for` loops and `def` are similar,
  and `.append()` raises `cannot call method 'append' on list`. Replace a loop by
  `cross=True`, a selection of several keypoints, or a list of `windows`.
- **`ValueError: concatenate() items must be Scalar expressions or numbers, got
  Vector`.** Call `.flatten()` or `.magnitude()` on the vector.
- **`ValueError: concatenate() cannot mix ShiftedScalar with Scalar, StaticScalar, or a
  number`.** After `.shift()`, and also after `.divide_dt()`, call
  `.finalize_shift("edge")` or `.finalize_shift(0.0)`. The result of `speed` and of the
  other functions with a window does not need this call.
- **`ValueError: speed() requires 'windows' keyword argument`.** `speed`, `velocity`,
  `angular_change`, `angular_speed`, `angular_velocity` and `projected_velocity` need
  `windows`, `fill` and `cross`. `gradient` needs `windows` and `fill`.
- **`ValueError: window must be odd, got 4`.** The size of a window is an odd integer of
  at least 3, or at most -3. `fill` is `"edge"` or a number.
- **`ValueError: cannot select by name 'neck': no layout available`.** Declare the source
  with a `Layout` in place of a number. A chained `.select` can use the names again. They
  are lost after `.to()`, `.magnitude()`, `.flatten()`, a shift by several offsets, and
  the feature functions. Select by name before these operations.

## Next step

`running_a_kernel.md` computes the features for the rats of one session, to check them.
`extraction_pipeline.md` computes them for a whole dataset. It also shows how to compute
the mean, the maximum and other statistics of each feature over a window.
