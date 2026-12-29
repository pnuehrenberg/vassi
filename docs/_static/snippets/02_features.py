from vassi.containers.sampling import KernelExtractor
from vassi.postural_features import Layout
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.temporal import Point

# the tracked points of an animal, in the order of the tracks
body = Layout().entry("nose").entry("neck").entry("center").entry("tail")
actor, recipient = Point("actor", body), Point("recipient", body)

# distances from the nose of the actor to three points of the recipient
nose = actor.select(["nose"])
others = recipient.select(["nose", "center", "tail"])
distances = distance(nose, others, cross=True)
extractor = KernelExtractor(
    distances.compile(),
    {"keypoints": "actor"},
    recipient_sources={"keypoints": "recipient"},
)
