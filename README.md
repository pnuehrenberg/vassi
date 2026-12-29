<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pnuehrenberg/vassi/main/docs/_static/vassi_logo_dark.svg">
  <img alt="vassi logo" src="https://raw.githubusercontent.com/pnuehrenberg/vassi/main/docs/_static/vassi_logo_light.svg" width="140">
</picture>

# vassi

vassi is a Python package that labels the behavior of tracked animals, for example when
one animal of a group chases another. You annotate a part of your data and train a
classifier with it, and the classifier labels the rest. vassi does not track animals. It
reads the positions that SLEAP, DeepLabCut or another tool has produced.

The [documentation](https://vassi.readthedocs.io/en/latest/) has guides for every step and the
reference.

## Installation

vassi is not on PyPI yet, and is installed from source for now. It needs a computer with
Linux and a processor from Intel or AMD. It was not tested on macOS or Windows. Your computer
compiles vassi, and needs Rust, LLVM 22 and a C compiler for it. conda installs them without
administrator rights:

```bash
conda create -n vassi --override-channels -c conda-forge python=3.12 rust "llvmdev=22.*" c-compiler binutils git
conda activate vassi
pip install git+https://github.com/pnuehrenberg/vassi.git
pip install scikit-learn
```

The third command takes about 5 minutes. scikit-learn is for the classifiers.

If you do not have conda, start with step 1 under
[Installation with conda](https://vassi.readthedocs.io/en/latest/installation.html#installation-with-conda).
The page also describes the installation with `apt`, a check, updates, and solutions to
common problems. On a computing cluster, start with
[the modules of the cluster](https://vassi.readthedocs.io/en/latest/installation.html#install-from-source-on-a-cluster)
instead.

## Example

The script uses a small dataset that comes with vassi. It has two cages with two animals
each, tracked for eight timestamps.

```python
from sklearn.ensemble import RandomForestClassifier

from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoping import grouping_scope
from vassi.doc_fixtures.containers import annotated_dataset_two_cages
from vassi.postural_features import concatenate
from vassi.postural_features.common import distance, speed
from vassi.postural_features.expressions.temporal import Point

# tracks and annotations of two cages with two animals each
dataset = annotated_dataset_two_cages()

# features: the distance between the animals and the speed of the actor
actor, recipient = Point("actor", 1), Point("recipient", 1)
apart = distance(actor, recipient, cross=False)
moving = speed(actor, windows=[-3], fill="edge", cross=False)
extractor = KernelExtractor(
    concatenate([apart, moving]).compile(),
    {"keypoints": "actor"},
    recipient_sources={"keypoints": "recipient"},
)

# one cage for the training, the other one for the test
by_cage = grouping_scope.Group({cage: cage for cage, _ in dataset.actors})
train, test = dataset.split(0.5, group_by=by_cage, random_state=0)


# the training rows: as many timestamps with approach as without
def sampling_fn(dataset, extractor, *, random_state=None):
    drawn, _ = dataset.sampler(random_state=random_state).sample_by_categories(
        {"background": 8, "approach": 8}, extractor
    )
    return drawn


# a classifier, trained on these rows of the train side
model, categories = train.fit(
    RandomForestClassifier(), extractor, sampling_fn, random_state=0
)

# the predicted intervals and the F1 score of each category
predicted = test.predict(model, extractor, category_config=categories).discretize()
print(predicted.predictions.select_metadata_columns(["actor", "recipient", "category"]))
print(predicted.f1_score_timestamps())
```

The last two lines print a table of the predicted intervals and one F1 score for each
category. Both scores are 1, because the two cages have the same tracks.
[Get started](https://vassi.readthedocs.io/en/latest/getting_started.html) explains a
similar script step by step.

## AI agents

If you work with an AI agent such as Claude Code or Codex, tell it to run
`vassi document` before it writes code. The command prints an overview of the guides and
the reference, with instructions for the agent.

## Problems and questions

Please open an [issue](https://github.com/pnuehrenberg/vassi/issues). If the installation
fails, read
[Problems of the build](https://vassi.readthedocs.io/en/latest/installation.html#problems-of-the-build)
first. To change vassi, open a pull request.
[CONTRIBUTING.md](https://github.com/pnuehrenberg/vassi/blob/main/CONTRIBUTING.md) describes
the steps.

## Citation

If you use vassi in your research, please cite the paper, and also the software with which
you tracked the animals and annotated their behavior.

Nührenberg Paul, Bose Aneesh PH, Jordan Alex (2025). vassi – verifiable, automated scoring
of social interactions in animal groups. *eLife* 14:RP108329.
https://doi.org/10.7554/eLife.108329.1

This is the reviewed preprint, and it is not revised yet.

```bibtex
@article{nuehrenberg2025vassi,
  title   = {vassi -- verifiable, automated scoring of social interactions in animal groups},
  author  = {Nührenberg, Paul and Bose, Aneesh PH and Jordan, Alex},
  journal = {eLife},
  volume  = {14},
  pages   = {RP108329},
  year    = {2025},
  month   = nov,
  doi     = {10.7554/eLife.108329.1},
}
```

The code and the examples of the paper are in version 0.0.1, under the tag
[v0.0.1](https://github.com/pnuehrenberg/vassi/tree/v0.0.1). That version is a different
package with the same name, and scripts for it do not run with the present one.

## License

[MIT](https://github.com/pnuehrenberg/vassi/blob/main/LICENSE)
