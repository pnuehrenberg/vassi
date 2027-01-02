"""Score animal behavior from tracked keypoints.

The sub-packages are for different steps of the work:

- :mod:`~vassi.trajectory` has the classes for tracks, which are stored as
  tables with one row per animal and :term:`timestamp <Timestamp>`, a point in
  time.
- :mod:`~vassi.tabular_intervals` has the classes for tables of annotated
  intervals.
- :mod:`~vassi.containers` combines both into datasets of individuals or of
  dyads, which are ordered pairs of two animals. It draws training
  :term:`samples <Sample>`, cross-validates classifiers and evaluates their
  predictions. A sample is one timestamp of one individual or dyad.
- :mod:`~vassi.postural_features` computes the features from which a classifier
  learns, such as distances and velocities.
- :mod:`~vassi.optimization` searches for good settings of the features, the
  sampling, the classifier and the postprocessing of its predictions.
- :mod:`~vassi.columnar_store` stores the tables of tracks and intervals.
- :mod:`~vassi.doc_fixtures` creates the small objects of the examples in this
  documentation.

Start with :class:`~vassi.trajectory.view.TimestampedView`, a view of the table
with your tracks, and :class:`~vassi.containers.dataset.Dataset`, which all later
steps need. ``vassi.document`` returns the guides and the reference as text.
"""

from . import columnar_store as columnar_store
from . import containers as containers
from . import postural_features as postural_features
from . import tabular_intervals as tabular_intervals
from . import trajectory as trajectory
from ._document import document as document

__all__ = ["document"]


def __dir__() -> list[str]:
    return __all__
