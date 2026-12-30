# Contributions to vassi

## Errors and questions

Open an [issue](https://github.com/pnuehrenberg/vassi/issues). For an error, include

- the line for vassi in the output of `uv pip freeze` or `pip freeze`, or the output of
  `git rev-parse HEAD` if you installed vassi from a clone,
- the version of Python and your operating system,
- a short script that shows the error,
- the complete error message.

Issues are public. Do not attach unpublished data. A few made-up tracks often show the same
error.

If the installation fails, read
[Problems](https://vassi.readthedocs.io/en/latest/problems_and_updates.html#problems) first.

## Changes

Open a pull request to change the code or the documentation. For a larger change, such as a
new feature, open an issue before you start.

1. Fork the repository and create a branch.
2. Set up the environment and make the change. [AGENTS.md](AGENTS.md) contains the commands,
   the layout of the code and links to the rules. If you work with an AI agent, tell it to
   read AGENTS.md first. Run `just hooks` once in your clone. Git then checks the format,
   the code and the types before each push, and stops the push if it finds an error.
3. If the behavior changes, add a test.
4. Run `just ci` until it passes, and commit the files that it changes too.
5. Open the pull request, and describe the change and the reason for it. After each push,
   GitHub runs all tests, most of them on Linux, macOS and Windows.
