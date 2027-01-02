.. meta::
   :description: Definitions of the terms that the vassi reference and the guides use, such as individual, dyad, trajectory, bout and scope.

========
Glossary
========

These words have a fixed meaning in the reference and the guides. The terms in a page
of the reference link to their definition here.

.. glossary::
   :sorted:

   Individual
       One tracked animal of a :term:`group <Group>`.

   Actor
       The :term:`individual <Individual>` whose behavior is labeled. In a
       :term:`dyad <Dyad>`, it is the first of the two. An actor is one individual
       in one :term:`group <Group>`, named by the pair ``(group, id)``. An animal
       that is tracked in two groups is two actors, even with the same id. A split
       into training and test data assigns whole actors. To keep all actors of one
       animal on the same side, use a
       :mod:`~vassi.containers.scoping.grouping_scope`. The animal can still be the
       :term:`recipient <Recipient>` in dyads of the other side, or a
       :term:`neighbor <Neighbor>` of an actor there.

   Recipient
       The second :term:`individual <Individual>` of a :term:`dyad <Dyad>`. The
       behavior of the :term:`actor <Actor>` is directed at it.

   Dyad
       An ordered pair of two :term:`individuals <Individual>` of one
       :term:`group <Group>`, the :term:`actor <Actor>` and the
       :term:`recipient <Recipient>`. ``(a, b)`` and ``(b, a)`` are two dyads.
       Social interactions are labeled and evaluated separately for each dyad.

   Neighbor
       Another :term:`individual <Individual>` of the same :term:`group <Group>`. At
       each :term:`timestamp <Timestamp>`, the nearest neighbor is the one with the
       smallest distance between a :term:`keypoint <Keypoint>` of the individual and a
       keypoint of the neighbor.

   Neighbor rank
       The number of :term:`neighbors <Neighbor>` that are closer to the
       :term:`actor <Actor>` of a :term:`dyad <Dyad>` than its
       :term:`recipient <Recipient>`. If the recipient is the nearest neighbor, the rank
       is 0. Neighbors at equal distance have the same rank.

   Group
       A set of :term:`individuals <Individual>` that were observed together, for
       example in one cage or one arena.

   Dataset
       A collection of one or more :term:`groups <Group>`. It contains the
       :term:`trajectories <Trajectory>` of all individuals. Annotations and
       predictions can be added to it.

   F1 score
       A number from 0 to 1 that measures the agreement between the predictions of one
       :term:`category <Category>` and the annotations. The best value is 1.
       The F1 score is the harmonic mean of precision and recall. Precision is the
       share of correct predictions among all predictions of the category. Recall is
       the share of its annotations that are predicted. vassi computes F1 scores for
       :term:`timestamps <Timestamp>`, for annotated :term:`intervals <Interval>` and
       for predicted intervals.

   Source
       In a feature config, a source is a named array that a
       :term:`kernel <Kernel>` reads from an
       :class:`~vassi.postural_features.InputData`, such as the coordinates of the
       actor. In the guides on the import of tracks and annotations, a source is
       the data on disk that you start from, such as a project folder with one file
       per session.

   Scope
       An object that you pass to a method to choose the data that the method applies
       to. There is a module for each kind of scope. A
       :mod:`~vassi.containers.scoping.source_scope` assigns arrays to individuals or
       dyads, and a :mod:`~vassi.containers.scoping.selection_scope` names the
       individuals that are selected. An
       :mod:`~vassi.containers.scoping.interaction_scope` defines the dyads whose
       annotations count, and a :mod:`~vassi.containers.scoping.grouping_scope` the
       :term:`actors <Actor>` that stay together in a split.

   Sample
       One :term:`timestamp <Timestamp>` of one :term:`individual <Individual>` or one
       :term:`dyad <Dyad>`, with its :term:`features <Feature>` and, if it is annotated,
       its label. A feature matrix has one row per sample and one column per feature.
       Classifiers learn from training samples, which a
       :class:`~vassi.containers.sampling.Sampler` draws from a :term:`group <Group>` or
       a :term:`dataset <Dataset>`.

   Sampling function
       A function that draws the training :term:`samples <Sample>` of a classifier from a
       :term:`dataset <Dataset>`. You write it and pass it to two methods.
       :meth:`~vassi.containers.dataset.AnnotatedDataset.k_fold_predict` calls it with
       the training side of each :term:`fold <Fold>`, and
       :meth:`~vassi.containers.dataset.AnnotatedDataset.fit` with the whole dataset.
       The function returns the features, the labels and the category configuration of
       the drawn samples. :class:`~vassi.containers.protocols.SamplingFn` describes its
       interface, and :class:`~vassi.containers.protocols.MultiTargetSamplingFn` the one
       for several :term:`targets <Target>`.

   Sampling factory
       A function that takes the parameters of a trial and returns a
       :term:`sampling function <Sampling function>`. With it, a search can also
       vary the settings of the sampling, such as the number of
       :term:`samples <Sample>` for each category. The factory does not receive the
       seed of a fold, which is passed to the sampling function directly.

   Fold
       One division of the data into a training side and a test side in a
       :term:`k-fold experiment <K-fold experiment>`.

   Leakage
       Information about the labels of the test side in the training data, also called
       data leakage. It makes the test score too high. In a dataset of
       :term:`dyads <Dyad>`, a training :term:`sample <Sample>` toward a test animal can
       leak the label of the reverse dyad, if this dyad is in the test set and both dyads
       share the same label at the same :term:`timestamp <Timestamp>`. The leak also
       requires symmetric :term:`features <Feature>`, such as distances. Labels can also
       leak if timestamps of the same animal are on both sides, or if a test animal is a
       :term:`neighbor <Neighbor>` in a training sample.

   K-fold experiment
       A cross-validation with k :term:`folds <Fold>`. In each fold, a classifier with
       the same settings is trained on one side and evaluated on the other. Each
       :term:`actor <Actor>` is on the test side of one fold. With the same seed, the
       folds and the seeds of the draws are the same in every run.

   Kernel
       The compiled form of a feature expression. A kernel reads
       :term:`sources <Source>`, such as the coordinates of an animal over time, and
       computes named :term:`features <Feature>` from them.

   Static kernel
       A :term:`kernel <Kernel>` for sources without a time axis, such as the
       corners of an arena. Its output does not have a time axis either. It is an
       array with two axes, the features and their values.

   Extractor
       An object that computes the :term:`features <Feature>` of a
       :term:`dataset <Dataset>`. A :class:`~vassi.containers.sampling.KernelExtractor`
       is a :term:`kernel <Kernel>` together with the columns of the dataset and the
       arrays that it reads as its :term:`sources <Source>`. A
       :class:`~vassi.containers.sampling.NeighborExtractor` computes features toward the
       nearest :term:`neighbors <Neighbor>`. A
       :class:`~vassi.containers.sampling.CombinedExtractor` puts the columns of several
       extractors side by side.

   Trajectory
       The time series of one :term:`individual <Individual>`, with one row per
       :term:`timestamp <Timestamp>` and columns such as the coordinates of its
       :term:`keypoints <Keypoint>`. An :term:`extractor <Extractor>` computes
       features from these columns. A :term:`DataStore` can contain the trajectories
       of many individuals. A
       :class:`~vassi.trajectory.trajectory.TrajectoryView` is a view of the rows of
       one of them.

   Posture
   Pose
       An array of the shape ``(T, N, 2)`` with the x and y coordinates of the
       :term:`keypoints <Keypoint>` of one :term:`individual <Individual>` over time.
       T is the number of :term:`timestamps <Timestamp>` and N the number of
       keypoints.

   Window
       An odd number of :term:`timestamps <Timestamp>`, centered on the one for
       which a value is computed. Speeds and moving averages are examples of values
       that are computed over a window. The functions in
       :mod:`vassi.postural_features.common` with a ``windows`` parameter take sizes
       with a sign and a magnitude of at least 3. The sign sets the order of the
       subtraction. For a feature with a direction, such as ``velocity``, a negative
       size gives the change from the earlier to the later timestamp, and a positive
       size gives its negation. For a feature without a direction, such as
       ``speed``, both give the same values.

   Feature
       A named scalar or vector that a :term:`kernel <Kernel>` computes, such as the
       distance between two animals or the velocity of a keypoint. Features of a
       :term:`trajectory <Trajectory>` have a value for every timestamp. The entries
       of a :term:`source <Source>`, such as the keypoints of a
       :term:`posture <Posture>` array, are also called features.

   Schema
       The description of the columns of a :term:`DataStore`. For each column, it
       declares the name, the element type, and the shape of the value in one row. A
       new store is created from a schema, and the file of a store contains its
       schema. Features are described in a :term:`config file`.

   Config file
       A description of :term:`features <Feature>` in Python syntax, as a ``.py``
       file or a string. It combines the expressions of
       :mod:`vassi.postural_features` and has exactly one ``.compile()`` call.
       ``load_config`` and ``load_config_str`` return the :term:`kernel <Kernel>`
       that it describes. ``validate_config`` and ``validate_config_str`` check it
       without compiling the kernel. The columns of a ``DataStore`` are described in
       a :term:`Schema`.

   DataStore
       The container in which vassi stores tables and trajectories, with one array
       per column. A store does not change after its creation, and its methods return
       a new store. When you read a column for rows that are consecutive in the store,
       the numpy array shares the memory of the store. For other rows, it is a copy.

   Score
   Scoring
       Scoring is the assignment of a behavior to timestamps or intervals, either by
       a person who annotates the data or by a classifier that predicts from the
       :term:`features <Feature>`. A score is also the number that a metric returns
       when predictions are evaluated, which means that they are compared with the
       annotations. An example is the :term:`F1 score` of a category.

   Timestamp
       One point in time of a series. In the timestamp column of a
       :term:`trajectory <Trajectory>`, it can be any time value, for example in
       seconds. In a :term:`dataset <Dataset>`, timestamps are whole numbers with a
       :term:`timestep <Timestep>` of 1. Arrays with a time axis have one entry per
       timestamp along their first axis. The data do not have to come from a video.

   Timestep
       The time from one :term:`timestamp <Timestamp>` to the next, for example 0.04 s
       at 25 timestamps per second. For a derivative such as a velocity, the change is
       divided by the number of timesteps between the two timestamps that are compared.

   Logical row space
       The positions 0 to ``len(view) - 1`` of the rows of a view. They do not depend
       on the place of the rows in the store. ``CollectionView`` and
       ``TimestampedView`` select rows by these positions.

   slice
       A selection of rows by their position in the :term:`Logical row space`.
       ``start`` and ``stop`` are integers, and the rows from ``start`` to
       ``stop - 1`` are selected. This is a :term:`Half-open interval`
       ``[start, stop)``, as in Python's built-in ``slice``. Negative positions and
       a ``stop`` past the last row raise an error.

   Interval
       One uninterrupted stretch of timestamps in one category. It is one row of an
       :term:`Interval table`. Several intervals in sequence can form a
       :term:`Bout`.

   Bout
       One or more :term:`intervals <Interval>` in sequence, separated by gaps of at
       most a chosen number of timestamps without an interval. The intervals can have
       different categories. An interval without a neighbor within this distance forms
       a bout by itself. Background intervals do not belong to a bout.
       ``resolve_overlapping_predictions`` always leaves them out, and ``aggregate``
       does if you pass ``background``.

       :meth:`~vassi.tabular_intervals.QuantizedIntervalTable.aggregate` groups the
       intervals of a table into bouts. If you group by the category column, each
       bout has a single category. With ``max_bout_gap``,
       :meth:`~vassi.containers.group.PredictedGroup.resolve_overlapping_predictions`
       compares the predicted bouts of one actor where they overlap, and cuts each
       interval to the timestamps that its bout keeps.

   Closed interval
       An interval ``[start, stop]`` that includes both ends. Interval tables store
       every behavior :term:`interval <Interval>` in this form. Python and numpy use
       the :term:`Half-open interval` for indexing, which excludes ``stop``.

   Half-open interval
       An interval ``[start, stop)`` that includes ``start`` and excludes ``stop``.
       Python and numpy use it for indexing, as in ``range(start, stop)``,
       ``slice(start, stop)`` and ``arr[start:stop]``. The :term:`slice` selector of
       vassi uses it for rows. The rows of an :term:`Interval table` or a
       :term:`Quantized interval table` are :term:`closed intervals <Closed interval>`.

   Id type
       The type of the ids of :term:`individuals <Individual>` and
       :term:`groups <Group>`, either integer or categorical. Integer ids are passed
       as ``int``, and categorical ids as ``str`` labels.

   Stratified
       A stratified draw reserves :term:`samples <Sample>` for each
       :term:`interval <Interval>` and splits the rest in proportion to the samples left
       in each. The draws of a ``Sampler`` are stratified, for example those of
       ``Sampler.subsample_indices``.

   Cardinality
       The number of :term:`features <Feature>` of an expression. For an expression
       that reads a :term:`source <Source>`, it is the length of the feature axis of
       the source. In a :term:`posture <Posture>` array, the positions along this axis
       are the :term:`keypoints <Keypoint>`. A :term:`Layout` can give them names. The
       number of values of a single feature is its :term:`Dimensionality`.

   Dimensionality
       The number of values of one :term:`feature <Feature>`. It is ``1`` for a scalar
       and ``2`` for the x and y of a vector or a point. A source of points with the
       shape ``(timestamps, 3, 2)`` has the :term:`cardinality <Cardinality>` 3 and
       the dimensionality 2.

   Cross
       The argument ``cross`` of the functions that combine two sets of
       :term:`features <Feature>`, or features with windows or time offsets. With
       ``True``, each feature of one set is paired with each feature of the other.
       With ``False``, the features are paired one to one, in order. A single feature
       is then paired with each feature of the other set. Otherwise both sets need the
       same number of features.

   Shift state
   Shifted expression
       A shifted expression reads its source at an offset from the current timestamp,
       for example two timestamps earlier. The shift state of a temporal expression is
       either shifted or unshifted. The two states have separate classes:
       ``ShiftedPoint`` and ``Point``, ``ShiftedVector`` and ``Vector``,
       ``ShiftedScalar`` and ``Scalar``.

   Keypoint
       One tracked point of the body, such as the nose, an ear or the base of the tail.

   Interaction
       A social behavior between two individuals. It is labeled as an
       :term:`interval <Interval>` ``(start, stop)`` with a category.

   Interval table
       A table with the columns ``start`` and ``stop`` and one
       :term:`interval <Interval>` per row. Further columns can contain metadata, such
       as the actor and the category. Annotations are stored in this form. The methods
       of a table return a new table and leave the original unchanged.

   Target
       A set of :term:`categories <Category>` that exclude each other, one of them the
       :term:`background <Background>`. It is described by a
       :class:`~vassi.containers.CategoryConfig`. Categories of different targets can
       occur at the same :term:`timestamp <Timestamp>`. A fly, for example, can chase
       another fly and extend a wing at it. A
       :class:`~vassi.containers.multi_target.MultiTargetDataset` contains the labels
       of several targets and trains a classifier for all of them.

   Category
       One of the exclusive labels of a :term:`target <Target>`, such as
       ``approach``. A timestamp that is labeled for a target has exactly one of its
       categories.

   Background
       The :term:`category <Category>` of a :term:`target <Target>` for the time in
       which none of its other categories occurs. The other categories are the
       foreground. Background is a label. If the behavior at a timestamp is not known,
       the timestamp is :term:`unlabeled <Unlabeled>`.

   Layout
       The names of the positions along the feature axis of a :term:`source <Source>`,
       in order, such as the :term:`keypoints <Keypoint>` of a
       :term:`posture <Posture>` array. With a layout, an expression can select them by
       name. See :class:`~vassi.postural_features.Layout`.

   Unlabeled
       A :term:`timestamp <Timestamp>` is unlabeled for a :term:`target <Target>` if
       the behavior at that time is not known. Unlabeled is not a category. The
       :term:`background <Background>` is a category, for the time in which no other
       category of the target occurs. With ``gaps="unlabeled"``,
       :meth:`~vassi.containers.dataset.Dataset.with_annotations` leaves the time
       outside the intervals unlabeled. Scores and draws by category leave unlabeled
       timestamps out.

   Quantized interval table
       An :term:`interval table <Interval table>` whose ``start`` and ``stop`` are whole
       numbers on a fixed time grid. Its method ``densify`` fills the time between the
       intervals with new rows.
