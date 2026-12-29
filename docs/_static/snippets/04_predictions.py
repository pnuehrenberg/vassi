# the probability of each category, averaged over five timestamps
predicted = test.predict(model, extractor, category_config=categories)
smoothed = predicted.smooth(5, "mean")

# the most probable category, without chases of one or two timestamps
labeled = smoothed.discretize().clean_predictions(min_duration=3)
columns = ["group", "actor", "recipient", "category"]
print(labeled.predictions.select_metadata_columns(columns))

# label new tracks in the same way, and save the intervals as a table
new = Dataset.from_file(Path("new_tracks.arrow"), element_type="dyad")
new_predicted = new.predict(model, extractor, category_config=categories)
new_labeled = new_predicted.smooth(5, "mean").discretize()
new_labeled = new_labeled.clean_predictions(min_duration=3)
new_labeled.predictions.to_csv(Path("new_intervals.csv"))
