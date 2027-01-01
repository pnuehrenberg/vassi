.. meta::
   :description: Verifiable, automated scoring of social interactions in animal groups.

vassi
=====

.. toctree::
   :hidden:
   :maxdepth: 2

   installation
   getting_started
   examples
   guides
   api/index
   GLOSSARY
   build_from_source
   clusters
   problems_and_updates

Start here
----------

vassi labels the behavior of tracked animals, for example when one animal of a group
chases another. In groups of any size, each label belongs to a single animal or to a pair of
animals, a :term:`dyad <Dyad>`. You need two kinds of data:

- **Tracks** of the animals, as x and y coordinates from SLEAP, DeepLabCut or another
  tool. vassi does not track animals.
- **Annotations** for a part of the tracks, for example from BORIS. They are a table with
  the start, the stop and the behavior of each interval, and with the animals that take
  part.

You can train a classifier with these annotations. It then labels the rest of the data. For
this, you write and run short Python scripts, change names and paths in the code of the
guides, and read error messages. You do not need Rust or machine learning code of your own.

The documentation has these pages:

- :doc:`Installation <installation>` has the commands for uv, conda and plain Python, on
  Windows, macOS and Linux.
- :doc:`Get started <getting_started>` explains a short script, from tracks and
  annotations to the evaluation of the predictions.
- :doc:`The examples <examples>` are notebooks with public datasets, from the download to
  the evaluation of the predictions.
- :doc:`The guides <guides>` each cover one step of the work with your own data. They
  list the decisions that you have to make first, show a complete script, and describe
  mistakes to avoid.
- If you work with an AI agent such as Claude Code or Codex, tell it to run
  ``vassi document``. The command prints an overview of the guides and the reference, with
  instructions for the agent. The section "Use with an AI agent" of :doc:`the page Guides
  <guides>` describes it.
- :doc:`The API reference <api/index>` describes every class and function.
- :doc:`The glossary <GLOSSARY>` explains the terms.
- :doc:`Build from source <build_from_source>` is for computers without a compiled package,
  and for people who want to change vassi.
- :doc:`Computing clusters <clusters>` describes the installation on a cluster, and jobs
  with SLURM and MPI.
- :doc:`Problems and updates <problems_and_updates>` has solutions to common problems with the
  installation, and the commands for updates and for the removal.

Overview
--------

These steps are one script. Select a step to see its code. The script reads files with
tracks and intervals. You can create these files with the guides
:doc:`guides/import_external_tracks` and :doc:`guides/import_annotations`. Every group in
``tracks.arrow`` has to be annotated completely. Replace the names of the groups, keypoints
and behaviors by those in your files. The last step needs a notebook and more packages.
:doc:`guides/reviewing_observations` describes it.

.. only:: html

   .. raw:: html

      <!-- cards -->

.. only:: markdown

   .. literalinclude:: _static/snippets/01_tracks.py
      :language: python
   .. literalinclude:: _static/snippets/02_features.py
      :language: python
   .. literalinclude:: _static/snippets/03_training.py
      :language: python
   .. literalinclude:: _static/snippets/04_predictions.py
      :language: python
   .. literalinclude:: _static/snippets/05_scores.py
      :language: python
   .. literalinclude:: _static/snippets/06_review.py
      :language: python

Citation
--------

If you use vassi in your research, please cite the paper, and also the software with which
you tracked the animals and annotated their behavior.

Nührenberg Paul, Bose Aneesh PH, Jordan Alex (2025). vassi – verifiable, automated scoring
of social interactions in animal groups. *eLife* 14:RP108329.
https://doi.org/10.7554/eLife.108329.1

This is the reviewed preprint of November 2025, and it is not revised yet.

.. code-block:: bibtex

   @article{nuehrenberg2025vassi,
     title   = {vassi -- verifiable, automated scoring of social interactions in animal groups},
     author  = {Nührenberg, Paul and Bose, Aneesh PH and Jordan, Alex},
     journal = {eLife},
     volume  = {14},
     pages   = {RP108329},
     year    = {2025},
     month   = nov,
     doi     = {10.7554/eLife.108329.1},
   }

`Video 1 of the preprint <https://datashare.mpcdf.mpg.de/s/P1aLCTkYK5AKvKX>`__ shows the
interactive validation tool of an earlier version of vassi. The present tool is described
in :doc:`guides/reviewing_observations`.
