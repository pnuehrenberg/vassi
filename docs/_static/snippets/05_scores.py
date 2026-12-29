# F1 scores from 0 to 1 (best), one for background and one for chase
print(labeled.f1_score_timestamps())  # counts timestamps
print(labeled.f1_score_annotations())  # counts annotated intervals
print(labeled.f1_score_predictions())  # counts predicted intervals

# timestamps by annotated category (rows) and predicted category (columns)
print(labeled.confusion_timestamps())

# each annotated interval with its predicted category, to find mistakes
print(labeled.annotations_with_predicted_category())

# each predicted interval with its annotated category
print(labeled.predictions_with_true_category())
