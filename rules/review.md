# vassi.review

`vassi.review` shows observations with their videos, in JupyterLab (`Review`) and in the
browser (`vassi review`). `python/vassi/review/` contains the server and `frontend/` the
page, a custom element `<vassi-review base="URL">` in Svelte 5. The page is the only client
of the server.

## Modules

- `_errors` and `_files` do not import other modules of the package. `_video`, `_tables` and
  `_project` read files. `_tracks` and `_observations` use `_tables`.
- `_clips` writes videos for playback and download, and `_backup` the unsaved edits.
- `_session` combines these modules, `_server` makes a session available over HTTP, and
  `_widget` and `_app` start it.
- `frontend/src/lib/` contains modules without markup, `frontend/src/views/` the parts of
  the page. `frontend/src/lib/components/` contains controls that do not know the app.
- `frontend/src/lib/components/ui/` contains components of shadcn-svelte. Do not edit them.
  Add others with `npx shadcn-svelte@latest add <name>`.

## Principles

1. **Public functions of vassi only** for tracks and observations.
2. **One frame number for picture and overlay.** The page derives it from the timestamp of
   a `VideoFrame` and draws both in the same task. Do not derive it from
   `video.currentTime`. Only browsers with the engine of Chrome have correct timestamps.
3. **Frame times from the file.** `Video.times` contains the time of each frame, also for
   variable frame rates.
4. **Limited answers.** `MAX_RANGE_BYTES` limits the answer to a range request, because
   jupyter-server-proxy collects complete answers in memory.
5. **One description of the overlay.** `overlay.ts` decides colors, order and sizes. A clip
   request contains the results, and `OverlayPainter` in `_clips.py` draws them.
6. **Menus in the top layer.** The cells of a notebook would cut them off otherwise. A click
   beside an open menu closes only this menu.
7. **Random paths.** The server listens on 127.0.0.1 only, and each session has a random
   path. Other users of the computer can see the arguments of a browser. The command
   therefore opens a link that works once.
8. **Requests name what the page shows.** The id of a table changes when its rows get other
   numbers, and the page keeps it together with the rows. The server refuses a request with
   an old id. The same applies to the edits that are taken back and to the time of a backup.
   The page then loads the current state.
9. **No lost edits.** A file is replaced only if it still has the content that was read, and
   only after the new one is complete. The server refuses to close or replace a table with
   unsaved edits, unless the request names it. The page then asks the user. It does not
   decide itself, because another view can have edited the table.

## Page and checks

Git ignores the built page. `just frontend` builds it into `python/vassi/review/static/`.
An installation without the page works, except for `vassi.review`.

`just ci` does not need Node or Chrome. After a change in `frontend/` or
`python/vassi/review/`, also run `just review`. It checks the TypeScript code and runs the
tests in Google Chrome, which read the frame number from the pixels of the picture and of
the overlay. The tests of the videos need `ffmpeg`.

`docs/review_example.py` writes the live example of the documentation, which works without
a server. The state then contains `read_only`, and the page hides everything that needs one.
