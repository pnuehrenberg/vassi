# Guides and pages

The guides are the Markdown files in `python/vassi/_document/prompts/`. The other pages are
the `.rst` files in `docs/`. The files in `docs/api/` are generated. `just docs` writes them,
and also `uv run python docs/conf.py`. Commit them if they change.

The readers know their animals and a little Python. Write the pages as documentation, and
explain a technical word where it first occurs.

## Two forms of a guide

A guide has two readers. The documentation shows it to people, and `vassi document <name>`
prints it for an AI agent. Text for the agent only is between two lines:

```text
<!-- agent-only -->
Confirm with the user whatever the request leaves open.
<!-- /agent-only -->
```

- The parts for the agent only are the commands that print the reference, an example of a
  request, and instructions such as the questions for the user. They do not contain Python
  code.
- All other text is for both. Write "you" and "this guide". Do not mention a user, a request
  or an agent.
- If a passage states a fact and also tells the agent what to do, only the instruction is
  for the agent.

`python/tests/test_document_views.py` checks the two lines, these words and the names of other
sections. `python/tests/test_document_prompts.py` checks the commands and the length. If a
guide is too long, shorten its text and keep the limit.

## Parts of a guide

1. A first sentence that names the task of the reader, such as "Load your tracking data".
   It is also the description of the page.
2. `## Pull the reference for this prompt` and `## The task prompt`, for the agent only: the
   commands that print the reference, and an example of a request.
3. `## Decide first`: the decisions before the start, each with its effect on the result.
4. `## A complete script`, with one heading for each step, such as
   ``### 3. Seconds to timestamps (`quantize`)``.
5. `## Other options`, or the name of a task as the heading. This part has the code that the
   script does not need. It does not change the variables of the script.
6. `## Mistakes to avoid`, with `### Wrong results without an error` and `### Errors`. An entry
   about an error starts with the name of the exception.
7. `## Next step` or `## Related`.

The guides use one example, an arena with three rats, and the same file names.
`docs/example_rats.py` makes the example files, which `docs/conf.py` adds to the documentation
and the tests of the guides use. A guide names the files and variables that it takes from an
earlier one. Write the name of another guide as `sampling.md`. The page shows it as a link.

## Code

- The code blocks are one script if you put them together. Each block is one step, and the
  text beside it explains the step.
- Write the code as readers would type it. Leave out `if __name__ == "__main__":`, a `main()`
  function and comments that serve as headings. Write a function only if a call needs it as
  an argument or the guide uses it several times.
- Write the imports in the first block that uses them, and all arguments in the call.
- Show a printed value in a comment beside or below the `print`.
- If readers would have to write a loop or a workaround, propose a function for it in vassi
  first.
- Name the language of every block: `python`, `bash` or `text`.

`python/tests/test_document_prompt_code.py` runs the code of all guides and compares the
printed values with the comments. `python/tests/test_docs_snippets.py` runs the code of the
README, of `docs/getting_started.rst` and of the start page.

## Scripts for other tools

A script in `scripts/` reads the files of a tool and writes the file from which vassi builds a
dataset: the tracks as `rats.arrow`, or the annotations as `observations.arrow`. It does not
write a CSV or another file in between. Keep code for a certain tool out of the package and
out of `import_external_tracks.md` and `import_annotations.md`.

- The names that readers change are at the top of a script. Do not write a `main()` or
  command line options.
- `write_tracks.py` contains the code that the scripts for tracks have in common. A script for
  another tool only contains the names, a function that reads one file, and the call. Readers
  save both files in one folder. Do not repeat this code in a script.
- Each script `import_<tool>.py` has a guide with the same name. It has the parts above, but
  the script takes the place of the code, except for the last step, which builds the dataset.
  Link to the script and to `write_tracks.py` on GitHub, each in a paragraph of its own, and do
  not repeat their code. `docs/conf.py` shows the code on the page, below the link. Describe
  the structure of the exported file, because some AI agents cannot open the link.
- `python/tests/test_import_scripts.py` runs the scripts on small invented files. Check a new
  script also with real files, which do not belong in the repository.

## Words

- Write "script" for a file with Python code, and "software" or the name of a tool for other
  programs. Do not write "program" for a script.
- Write "AI agent" for software such as Claude Code or Codex that can run commands. A "chat"
  cannot run commands.
- Use verbs that fit their subject. A classifier predicts or assigns, and a function computes
  or returns. Write "The classifier predicts the behavior of the resident at each timestamp".
  Do not write "The classifier says at each timestamp whether the resident attacks".
- Do not use a clause with "what", "whether" or "how" as the subject or object if a plain noun
  has the same meaning. Write "One person annotated the behavior of the resident". Do not
  write "One person annotated what the resident does". Keep the verb for an action. Write
  "helps you choose the values". Do not write "helps you with the selection of the values".
- Show an order of calls as a table or a numbered list. Only text for the agent can show it
  with arrows.

## Notebooks

The notebooks in `examples/` are pages of the documentation. Each one takes a public dataset
from the download to the scores. All of them have the same form. Keep it in a new one.

- The headings are `# <Animals>: <behaviors>`, `## Data`, `## Tracks`, `## Annotations`,
  `## Features`, `## Training and test data`, `## Training`, `## Predictions`,
  `## Evaluation` and `## Results and next steps`, in this order. A code cell is one step, with text above it.
- The same step has the same sentences and the same names in the code, such as `annotated`,
  `features`, `extractor`, `predicted` and `refined`. Take them from another notebook, and
  change them only where the data differ.
- A numbered list is for steps that run in this order. A bulleted list explains names that
  readers look up one at a time: the functions in a feature cell, the three score levels and
  the guides at the end. An item starts with the name in code or with the link, and ends with
  a period. A table shows the same property of several things, such as the definitions of the
  categories. All other text is prose, without bold words.
- Each notebook has four figures of `examples/example_data/figures.py`: `pose_layout`,
  `postures`, `timeline` and `confusion_matrices`. A notebook with more than two animals per
  group also has `arena`. The cell selects the data, and the module draws them. The module of
  the dataset contains the drawing of the animal, and the color of each category in `COLORS`.
- Choose the examples for `postures` and `arena` by eye, and say so in the text. Say also that
  the drawing of the animal is fitted to the keypoints for illustration. Do not take the
  examples from the test side. In a cross-validation, every group is tested once, and this rule
  does not apply.
- Each figure has an alternative text in the metadata of its cell, under `mystnb.image.alt`.
- A module in `examples/example_data/` downloads the data from their public source, checks a
  checksum and converts them. Its function `download` returns the paths of the files.
- `docs/examples.rst` shows each notebook with a picture, which
  `uv run python docs/example_pictures.py` draws. For a new notebook, add one pair from its
  figure of `postures` to this script and an entry to the page.
- `just examples` runs all notebooks and stores their output, which the documentation shows
  as it is. Run it after a change to the package that affects them. A notebook takes a few
  minutes at most, and training and prediction are its longest steps.
- Cite the dataset with its license, and give a source for every statement about the
  biology of the animals.
- Link a citation to its DOI. In parentheses, write `([Bose et al., 2020](...))`. As a part of
  the sentence, write `[Sun and colleagues (2022)](...) describe the challenge`.
- Do not choose a setting by the scores of the test side. Show the scores of every category.
  Write that they are a demonstration.
- Describe predictions outside the annotated time as unknown, also in the figures.

## New guides

Add the file to `docs/guides.rst`, in the text and in the list at the end. Write a test
`test_<name>_runs` in `python/tests/test_document_prompt_code.py`.
