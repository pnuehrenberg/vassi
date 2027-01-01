.. meta::
   :description: Fifteen guides, from tracking data to the evaluation of predictions.

Guides
======

Each guide covers one step of the work with your own data. It lists the decisions that
you have to make first, shows a complete script and explains its parts, and describes
mistakes to avoid. For a shorter introduction, read :doc:`getting_started`.

Use the guides in the order below. Their example is an arena with three rats. Each guide
names the files and variables that it takes from the ones before it. Put your own files in
the place of those of the rats, or try the guides with the example files first.

Example files
-------------

Download `example_rats.zip <_static/example_rats.zip>`__ and unpack it into an empty folder.
Write the scripts of the guides in this folder. It contains four files:

``session_01.csv`` and ``session_02.csv``
   The tracks of the three rats in two sessions. In
   :doc:`guides/import_external_tracks`, use the section "Wide CSV".
``scores.csv``
   The annotations of both sessions. In :doc:`guides/import_annotations`, use the section
   "Intervals from a CSV".
``session_03.csv``
   The tracks of a session without annotations, which
   :doc:`guides/training_a_classifier` uses as a new recording.

The data are invented. A script moves the rats by simple rules, and each session has only
120 timestamps. The scores of a classifier on these data do not mean anything.

The files are not in the form of SLEAP, DeepLabCut or BORIS. Leave out the guides on these
tools, and start with :doc:`guides/import_external_tracks`. Two other guides need more
data. :doc:`guides/reviewing_observations` needs the videos of the sessions, and
:doc:`guides/several_targets` needs annotations of a second behavior that can occur at the
same time.

Some guides leave out the landmarks of the arena. In the example, they are at these
positions, in pixels. Write these lines in the place of the three lines with ``...``:

.. code-block:: python

   import numpy as np

   corners = np.asarray([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float64)
   food = np.asarray([[580, 60]], dtype=np.float64)
   shelter = np.asarray([[85, 70]], dtype=np.float64)

:doc:`guides/running_a_kernel` calls a function ``load_my_pose``. This one returns the
poses of a rat in the first session, from the file ``rats.arrow``:

.. code-block:: python

   from vassi.containers.dataset import Dataset

   individuals = Dataset.from_file("rats.arrow", element_type="individual")


   def load_my_pose(name):
       return individuals.get("session_01").get(name).trajectory.column("keypoints")

Data import
-----------

:doc:`guides/import_sleap`
   Write the tracks of SLEAP to the file ``rats.arrow``, and build a dataset from it. You
   need the exported files, and two scripts that the guide links to.
:doc:`guides/import_deeplabcut`
   Do the same with the tracks of DeepLabCut.
:doc:`guides/import_external_tracks`
   Write the tracks of any other tool to ``rats.arrow``. You need them as CSV files or as
   numpy arrays.
:doc:`guides/import_boris`
   Write the events of BORIS to the file ``observations.arrow``, and attach them to the
   tracks. You need ``rats.arrow``, the exported file, and a script that the guide links to.
:doc:`guides/cleaning_annotations`
   Remove duplicates, resolve disagreements and join short pieces in a table of scored
   intervals. You can leave this guide out if your table does not have such problems.
:doc:`guides/import_annotations`
   Attach annotated behavior from any other source to the tracks, and write the intervals to
   ``observations.arrow``. You need ``rats.arrow`` and a table of intervals. The table can
   be a CSV file or the result of the guide before.

Features of movement and posture
--------------------------------

:doc:`guides/feature_config`
   Write down the features to compute, in the file ``arena_config.py``. You need the names
   and the order of your keypoints.
:doc:`guides/running_a_kernel`
   Compute the features for the dyads of one group, to check them. You need
   ``arena_config.py``, and numpy arrays with the tracks of the group and the landmarks of
   the arena.
:doc:`guides/extraction_pipeline`
   Compute the features for all dyads of a dataset, or for single animals toward their
   nearest neighbors. You need ``rats.arrow``, ``arena_config.py`` and the landmarks. For
   features with labels, you also need ``observations.arrow``.

Training and evaluation
-----------------------

:doc:`guides/sampling`
   Choose the timestamps on which the classifier is trained. You need the annotated
   dataset and the extractor from the guides above.
:doc:`guides/training_a_classifier`
   Train a classifier, and estimate its performance on animals that are not in its training
   data. You need the annotated dataset and the extractor here too.
:doc:`guides/refining_predictions`
   Smooth and clean the predictions, and compare them with the annotations. You need the
   predictions, the classifier and the test animals of the guide before.
:doc:`guides/reviewing_observations`
   Look at annotated or predicted intervals in the video, and correct them. You need the
   videos, the files with the tracks and annotations, and the cleaned predictions of the
   guide before.
:doc:`guides/several_targets`
   Train, refine and evaluate a classifier for behaviors that can occur at the same time. You
   need a table of intervals for each behavior and the extractor. The guide takes the
   place of :doc:`guides/training_a_classifier` and :doc:`guides/refining_predictions`,
   and refers to their explanations.
:doc:`guides/searching_for_settings`
   Search for better settings of a classifier, for one or several behaviors at a time,
   compare them with the ones that you use now, and evaluate the final model. You need the
   annotated dataset, the extractor, the split into a train and a test side, and a
   cross-validation that works.

Use with an AI agent
--------------------

An AI agent that runs on your computer, such as Claude Code or Codex, can print and read
the guides and the reference. Tell it to start with the command ``vassi document``, for
example:

   Run ``vassi document`` and follow the instructions in its output. Then write a script
   that trains a classifier on the tracks in ``rats.arrow`` and the annotations in
   ``scores.csv``.

The command prints an overview of the guides and modules, and tells the agent how to read
the pages that it needs. ``vassi document <name>`` prints a guide with additional
instructions. They list the questions that the agent should ask you, and the pages of the
reference that it should read first. The name of a guide is the last part of the address
of its page. For example, ``vassi document sampling`` prints :doc:`guides/sampling`. The
same command prints the reference of any class or function, see :func:`vassi.document`. If
you installed vassi with uv, put ``uv run`` before the command.

If you use a chat that cannot run commands, run them yourself and paste the output into
the chat. With ``--clipboard``, the command copies its output instead of printing it.

.. toctree::
   :hidden:

   guides/import_sleap
   guides/import_deeplabcut
   guides/import_external_tracks
   guides/import_boris
   guides/cleaning_annotations
   guides/import_annotations
   guides/feature_config
   guides/running_a_kernel
   guides/extraction_pipeline
   guides/sampling
   guides/training_a_classifier
   guides/refining_predictions
   guides/reviewing_observations
   guides/several_targets
   guides/searching_for_settings
