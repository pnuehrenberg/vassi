.. meta::
   :description: Notebooks with public datasets, from the download to the evaluation.

Examples
========

Each example is a notebook with a public dataset. It downloads the data, trains a
classifier, and compares the predictions with the annotations. The settings are simple, and
the scores are a demonstration and not a benchmark. The :doc:`guides` explain each step.

Each picture shows two animals of a dataset, as drawings that are fitted to their tracked
keypoints. The :term:`actor <Actor>` is the animal whose behavior is described. The
transparent shapes show both animals at earlier timestamps.

.. rst-class:: examples

- .. image:: _static/examples/mice.png
     :alt: Two mice from above. The nose of the actor is at the tail base of the recipient.

  :doc:`examples/mice`

  Three behaviors of a resident mouse toward an intruder: attack, investigation and
  mounting. This is the shortest example, with a single split into a train and a test side.

- .. image:: _static/examples/cichlids.png
     :alt: Two cichlids from above, side by side, with their heads in opposite directions.

  :doc:`examples/cichlids`

  Displays, bites and chases in groups of 15 fish. The classifier also predicts the
  recipient of each behavior.

- .. image:: _static/examples/flies.png
     :alt: Two flies from above. The actor is behind its neighbor and extends one wing.

  :doc:`examples/flies`

  Chases and wing extensions in groups of nine or ten flies. The two behaviors can occur at
  the same time, and the features describe each fly and its nearest neighbors.

Run an example
--------------

If the command ``git`` is missing, install it from
`git-scm.com <https://git-scm.com/downloads>`_. In the folder of your project with uv, run:

.. code-block:: bash

   git clone https://github.com/pnuehrenberg/vassi.git
   uv add jupyterlab ipywidgets matplotlib scikit-learn xgboost
   uv run jupyter lab vassi/examples

Stay in the folder of your project for the last command. In the folder ``vassi``, ``uv run``
compiles vassi from its source code. In another active environment, write ``pip install`` in
place of ``uv add``, and ``jupyter lab vassi/examples`` for the last command.

Open a notebook in JupyterLab and run its cells from top to bottom. The first run downloads
the data into the folder ``vassi/examples/data``: 457 MB for the mice, 10 MB for the
cichlids and 127 MB for the flies. The conversion of the mouse data needs about 3 GB of
memory.

.. toctree::
   :hidden:

   examples/mice
   examples/cichlids
   examples/flies
