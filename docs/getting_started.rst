.. meta::
   :description: From tracks and annotations to a trained classifier, cleaned predictions and their evaluation, in one short script.

Get started
===========

This page trains a classifier on a small dataset that comes with vassi. The dataset has
two cages with two animals each, tracked for eight timestamps. The script also uses
scikit-learn. :doc:`installation` describes how to install both.

Copy the Python blocks into one file, from top to bottom, and save it as ``first_script.py`` in
the folder of your project. In the terminal, go to this folder with ``cd``, and run:

.. code-block:: bash

   uv run python first_script.py

In another active environment, the command is ``python first_script.py``. You can also copy each
block into a cell of a notebook in JupyterLab, and run the cells in this order. JupyterLab has
to run in the same environment as vassi, see :ref:`notebooks`. The other blocks on this page
show the output.

Tracks
------

The tracks are in a :class:`~vassi.containers.dataset.Dataset`. Each element of this one
is a :term:`dyad <Dyad>`, an ordered pair of an actor and a recipient.

.. code-block:: python

   from vassi.doc_fixtures.containers import dataset_two_cages

   dataset = dataset_two_cages()
   print(dataset)

.. code-block:: text

   Dataset[Dyad](len=2, num_samples=32)

In the output, ``len`` is the number of cages. ``num_samples`` counts the eight timestamps
of each of the four dyads.

For your own tracks, import ``Path`` from ``pathlib`` and ``Dataset`` from
``vassi.containers.dataset``, and replace ``dataset = dataset_two_cages()`` by
``dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")``.
:doc:`guides/import_external_tracks` shows how to write such a file.

Annotations
-----------

Annotations are a table of intervals, each with a category. In this dataset, a column of
the tracks contains the category of every timestamp, and ``extract_observations``
converts it to intervals. :doc:`guides/import_annotations` shows how to read them from a
CSV file, and :doc:`guides/import_boris` how to read the events of BORIS.
:class:`~vassi.containers.CategoryConfig` names the categories and the background.

.. code-block:: python

   from vassi.containers import CategoryConfig, extract_observations

   behaviors = CategoryConfig(["background", "approach"], background="background")
   intervals = extract_observations(dataset, column="annotation")
   annotated = dataset.with_annotations(intervals, category_config=behaviors)
   print(annotated.num_samples_by_category())

.. code-block:: text

   {'approach': 16, 'background': 16}

Features
--------

A kernel computes :mod:`features <vassi.postural_features.common>` for every timestamp.
The features here are the distance between the two animals and the speed of the actor.
With ``windows=[-3]``, the speed is computed over a :term:`window <Window>` of three
timestamps. It is the distance between the positions one timestamp before and one
timestamp after, divided by the two timesteps between them. The minus sign sets the
direction of time. The distance is the same in both directions, and ``[3]`` gives the
same speed.
:class:`~vassi.containers.sampling.KernelExtractor` sets which column of the tracks the
kernel reads for each of the two animals. :doc:`guides/feature_config` builds a larger
kernel.

.. code-block:: python

   from vassi.containers.sampling import KernelExtractor
   from vassi.postural_features import concatenate
   from vassi.postural_features.common import distance, speed
   from vassi.postural_features.expressions.temporal import Point

   actor, recipient = Point("actor", 1), Point("recipient", 1)  # one keypoint each
   apart = distance(actor, recipient, cross=False)
   moving = speed(actor, windows=[-3], fill="edge", cross=False)
   extractor = KernelExtractor(
       concatenate([apart, moving]).compile(),
       {"keypoints": "actor"},
       recipient_sources={"keypoints": "recipient"},
   )

Split by animal
---------------

Test a classifier on animals that are not in the training data. This dataset has four
animals, because the ``resident`` and the ``intruder`` of one cage are not those of the
other. :class:`~vassi.containers.scoping.grouping_scope.Group` keeps both animals of a
cage on the same side of the split. Each key of its mapping is a group, and the value names
the block that stays together. Here, each cage is a separate block.
:doc:`guides/training_a_classifier` shows how to split animals that are in several groups.

.. code-block:: python

   from vassi.containers.scoping import grouping_scope

   by_cage = grouping_scope.Group({cage: cage for cage, _ in annotated.actors})
   train, test = annotated.split(0.5, group_by=by_cage, random_state=0)

Training
--------

``train.sampler()`` returns a :class:`~vassi.containers.sampling.Sampler`, which draws
timestamps for the training, here the same number for each category. ``X`` contains the
features of each drawn timestamp, and ``y`` its label. ``categories`` has the names of the
labels. Train a classifier of scikit-learn with ``X`` and ``y`` as usual. The last element
of the draw is a sampler without the drawn timestamps, which the script does not need.
:doc:`guides/sampling` describes other draws.

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier

   (X, y, categories), _ = train.sampler(random_state=0).sample_by_categories(
       {"background": 8, "approach": 8}, extractor
   )
   model = RandomForestClassifier(random_state=0)
   model.fit(X, y)

Classifiers of other packages also work if they have the methods of
:class:`~vassi.containers.protocols.Classifier`, for example ``XGBClassifier`` of XGBoost.

A cross-validation estimates the performance of the classifier on new animals, without
the test animals. It repeats the draw and the training with different animals.
:doc:`guides/training_a_classifier` cross-validates a classifier and combines the draw and
the training in one call.

Predictions and evaluation
--------------------------

``predict`` returns an :class:`~vassi.containers.dataset.AnnotatedPredictedDataset` with a
probability for each category and timestamp. ``smooth`` averages the probabilities over
three timestamps, and ``discretize`` assigns the most probable category to each timestamp.
``clean_predictions`` first fills gaps of one timestamp between two intervals of the same
behavior. Intervals of one actor toward two recipients can overlap, and
``priority="mean_probability"`` gives the shared timestamps to the interval with the
higher mean probability. Such overlaps do not occur here, because each actor has a single
recipient. At the end, behaviors that are shorter than two timestamps become background.

.. code-block:: python

   predicted = test.predict(model, extractor, category_config=categories)
   cleaned = (
       predicted.smooth(3, "mean")
       .discretize()
       .clean_predictions(max_gap=1, min_duration=2, priority="mean_probability")
   )
   print(cleaned.predictions.select_metadata_columns(["actor", "category"]))
   print(cleaned.f1_score_timestamps())
   print(cleaned.f1_score_annotations())
   print(cleaned.f1_score_predictions())

.. code-block:: text

   QuantizedIntervalTable: 8 rows x 4 columns
   ┌───────┬──────┬──────────┬────────────┐
   │ start │ stop │ actor    │ category   │
   │ ---   │ ---  │ ---      │ ---        │
   │   int │  int │ cat[2]   │ cat[2]     │
   ╞═══════╪══════╪══════════╪════════════╡
   │     1 │    2 │ resident │ background │
   │     3 │    4 │ resident │ approach   │
   │     5 │    6 │ resident │ background │
   │     7 │    8 │ resident │ approach   │
   │     1 │    2 │ intruder │ background │
   │     3 │    4 │ intruder │ approach   │
   │     5 │    6 │ intruder │ background │
   │     7 │    8 │ intruder │ approach   │
   └───────┴──────┴──────────┴────────────┘
   [1. 1.]
   [1. 1.]
   [1. 1.]

``start`` and ``stop`` are the first and the last timestamp of a predicted interval. The
last three lines are :term:`F1 scores <F1 score>`, which measure the agreement between the
predictions and the annotations. They count timestamps, annotated intervals and predicted
intervals, in this order. The values of a line follow the order of
``categories.categories``, background and then approach. These scores do not show how good
the classifier is, because both cages have the same tracks.
:doc:`guides/refining_predictions` explains the three scores. It also shows how to choose
settings such as the three timestamps of ``smooth`` without the test animals.

On Windows, add ``-X utf8`` if you write the output into a file, for example
``uv run python -X utf8 first_script.py > output.txt``. Otherwise, Python can raise
``UnicodeEncodeError``, because the default encoding lacks the lines of the table.

Your own data
-------------

:doc:`guides` has one guide for each step, from reading your tracks to evaluating the
predictions. If you work with an AI agent such as Claude Code or Codex, tell it to run
``vassi document`` before it writes code. The section "Use with an AI agent" of the guides
page describes this command.
