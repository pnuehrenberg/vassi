from pathlib import Path

from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.tabular_intervals import QuantizedIntervalTable

# a dyad is a pair of two animals, the actor and the recipient
tracks = Dataset.from_file(Path("tracks.arrow"), element_type="dyad")

# start, stop, group, actor, recipient and category of each interval
intervals = QuantizedIntervalTable.from_file(Path("intervals.arrow"))
behaviors = CategoryConfig(["background", "chase"], background="background")

# time without an interval counts as background
dataset = tracks.with_annotations(intervals, category_config=behaviors)
print(dataset.num_samples_by_category())  # number of timestamps
