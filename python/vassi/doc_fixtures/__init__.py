"""Functions that build the small datasets and other objects of the examples.

Many examples in this reference import a function from this package and call it
to get their data. The description of the function lists the contents of the
data, for example the numbers of animals and timestamps, and the annotations. The
example of the function shows the code that builds the same object.

There is one module for each package whose examples need such objects:

- :mod:`~vassi.doc_fixtures.containers` builds individuals, dyads, groups and
  datasets, with and without annotations and predictions. Most of them have two
  animals per group and eight timestamps. The module also builds a dataset with
  several targets, a :class:`~vassi.containers.CategoryConfig`, a
  :class:`~vassi.containers.sampling.Sampler`, a
  :class:`~vassi.containers.sampling.KernelExtractor` and a
  :class:`~vassi.containers.sampling.DistanceMatrix`.
- :mod:`~vassi.doc_fixtures.trajectory` builds trajectories with and without
  gaps, and views of the rows of one or several animals.
- :mod:`~vassi.doc_fixtures.tabular_intervals` builds interval tables with float
  and with integer boundaries.
- :mod:`~vassi.doc_fixtures.columnar_store` builds a view of a table with two
  columns.
- :mod:`~vassi.doc_fixtures.postural_features` builds a layout, which names the
  keypoints of an animal, and an expression for the positions of keypoints.
- :mod:`~vassi.doc_fixtures.optimization` builds the parameters, the extractor
  factory and the sampling function of a trial, and a
  :class:`~vassi.optimization.KFoldExperiment` with them.

The name of a function describes the object that it builds.
For example, ``annotated_dataset_two_cages`` builds an
:class:`~vassi.containers.dataset.AnnotatedDataset` with two cages. Each call
returns a new object with the same content, and an example cannot change the
data of another one. The functions do not read files.

Start with :func:`~vassi.doc_fixtures.containers.dataset_two_cages` and
:func:`~vassi.doc_fixtures.containers.annotated_dataset_two_cages`. Most
examples for groups, datasets and samplers use this data or one cage of it, and
so does :doc:`/getting_started`.
"""

# Name a new function <concept>_<purpose>, the object that it builds and then
# what is special about it. The examples import the functions from their
# modules. This package does not export them.
__all__: list[str] = []
