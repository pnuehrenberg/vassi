.. meta::
   :description: Top-level index of the vassi Python API: trajectory, tabular_intervals, containers, postural_features, optimization, review, columnar_store, doc_fixtures.

API Reference
=============

The packages, roughly in the order in which you use them:

:doc:`trajectory <trajectory/index>`
   Time-series views over a DataStore with interpolation and indexing by Timestamp.
:doc:`tabular_intervals <tabular_intervals/index>`
   Store timed intervals, such as behavior annotations, in immutable tables.
:doc:`containers <containers/index>`
   Individuals, dyads, groups and datasets with behavior annotations and predictions.
:doc:`postural_features <postural_features/index>`
   Compute features such as distances, speeds and angles from tracked keypoints.
:doc:`optimization <optimization/index>`
   Search the settings of a behavior classification with cross-validation.
:doc:`review <review/index>`
   Browse, check and edit observations, and play back their videos.
:doc:`columnar_store <columnar_store/index>`
   Immutable columnar storage for tabular and trajectory data.

The data that the examples in the reference use:

:doc:`doc_fixtures <doc_fixtures/index>`
   Functions that build the small datasets and other objects of the examples.

The function that returns these pages as text, for example for an AI agent:

.. autofunction:: vassi.document

.. toctree::
   :hidden:
   :maxdepth: 2

   trajectory/index
   tabular_intervals/index
   containers/index
   postural_features/index
   optimization/index
   review/index
   columnar_store/index
   doc_fixtures/index
