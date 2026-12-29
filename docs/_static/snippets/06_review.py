from vassi.review import Review

# the predicted chases in the video, the least certain ones first
# a video has the name of its group, such as b_day1.mp4
review = Review(
    tracks=labeled,
    videos="videos",
    table="predictions",
    filters={"category": ["chase"]},
    sort={"mean_probability": "asc"},
)
review  # the last line of a notebook cell shows the table

# in the next cell: all predictions, with your corrections
corrected = review.tables["predictions"]
corrected.to_file(Path("corrected_intervals.arrow"))
