"""Browse, check and edit observations, and play back their videos.

Note:
    This module needs the packages of the extra ``review`` of vassi. Install them
    with ``pip install "vassi[review]"``. If you installed vassi from its repository
    on GitHub, also build the interface, as the guide
    :doc:`reviewing_observations </guides/reviewing_observations>` describes.
"""

try:
    from ._widget import Review
except ModuleNotFoundError as error:
    raise ImportError(
        f"vassi.review needs the package {error.name}. Install it with: "
        + 'pip install "vassi[review]"'
    ) from error

__all__ = ["Review"]
