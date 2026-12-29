from sklearn.ensemble import RandomForestClassifier
from vassi.containers.scoping import grouping_scope

# the cage of each group
# groups of one cage have the same animals and stay on one side
cages = {"a_day1": "a", "a_day2": "a", "b_day1": "b", "b_day2": "b"}
by_cage = grouping_scope.Group(cages)
train, test = dataset.split(0.5, group_by=by_cage, random_state=0)

# draw up to 1000 timestamps of each category, with features X and labels y
sizes = {"background": 1000, "chase": 1000}
sampler = train.sampler(random_state=0)
(X, y, categories), _ = sampler.sample_by_categories(sizes, extractor)
print(X.shape)  # number of drawn timestamps and of features

# other classifiers of scikit-learn work too, if they have predict_proba
model = RandomForestClassifier(random_state=0).fit(X, y)
