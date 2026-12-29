/** Requests to the server of the widget. The types mirror `_server.py` and `_project.py`. */

export type Id = number | string;

export interface Project {
  tracks: string | null;
  observations: Record<string, string>;
  /** Consecutive files by group. */
  videos: Record<string, string[]>;
  settings: Record<string, unknown>;
}

/** The files that are not named stay. An empty list removes the video of a group. */
export interface ProjectChanges {
  tracks?: string;
  /** Files with observations. The server chooses the names of their tables. */
  added?: string[];
  /** Names of tables. */
  removed?: string[];
  videos?: Record<string, string[]>;
  settings?: Record<string, unknown>;
}

export interface VideoState {
  width: number;
  height: number;
  rate: number;
  /** Ids of the files. */
  files: string[];
}

export interface GroupState {
  id: Id;
  individuals: Id[];
  /** Range of the timestamps at which the individuals are tracked. */
  first: number | null;
  last: number | null;
  /** Id of a file for each coordinate column. The layout is that of `TrackWindow`. */
  tracks: Record<string, string>;
  video: VideoState | null;
}

/** Without a limit, a side of a range is open. */
export type Filter =
  | { type: "values"; selected: number[] }
  | { type: "range"; lower: number | null; upper: number | null }
  | { type: "quantiles"; lower: number; upper: number };

export type Filters = Record<string, Filter>;

export interface SortKey {
  key: string;
  descending: boolean;
}

/** The table, filters and order with which the page opens. */
export interface ViewState {
  table: string;
  filters: Filters;
  order: SortKey[];
}

export interface State {
  /** The answers are files that a server has sent before, as in the documentation. */
  read_only?: true;
  project: Project;
  folder: string;
  video_suffixes: string[];
  groups: GroupState[];
  /** Number of keypoints by coordinate column. */
  keypoints: Record<string, number>;
  tables: Record<string, TableInfo>;
  view: ViewState | null;
}

export interface TableInfo {
  /** Address of the table with its current rows. It changes with their numbers. */
  id: string;
  edited: boolean;
  /** The boundaries were times, and are timestamps now. */
  converted: boolean;
  /** Time of unsaved edits from another session. */
  backup: string | null;
}

export interface Change {
  column: string;
  /** `null` is a missing number. */
  before: Id | null;
  after: Id | null;
}

/**
 * Columns of a table, the edits by row, and all deleted rows. The answer to a change only contains
 * the columns and the history that are different.
 */
export interface TableState {
  columns: ColumnData[];
  history: Record<number, Change[]>;
  deleted: number[];
  edited: boolean;
}

export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Consecutive frames with the same colors and labels. The fields are explained in `_clips.py`. */
export interface ClipSpan {
  first: number;
  last: number;
  colors: [individual: number, color: string][];
  labels: string | null;
}

export interface ClipOverlay {
  column: string;
  keypoints: number[];
  segments: [number, number][];
  line_width: number;
  radius: number;
  spans: ClipSpan[];
}

export interface ClipRequest {
  group: string;
  first: number;
  last: number;
  purpose: "playback" | "download";
  region: Region;
  width: number;
  height: number;
  background: string | null;
  rate: number;
  overlay: ClipOverlay | null;
}

export interface ClipState {
  id: string;
  done: number;
  total: number;
  state: "running" | "finished" | "failed";
  error: string | null;
}

/** One column. The values of a category are positions in `categories`. */
export interface ColumnData {
  key: string;
  kind: "int" | "float" | "category";
  categories: string[];
  /** Missing numbers are `NaN`. */
  values: number[];
  editable: boolean;
}

export interface Folder {
  path: string;
  parent: string;
  entries: { name: string; path: string; folder: boolean }[];
}

/** The table, its edits or its backup have changed in another view of the widget. */
export class StaleTable extends Error {}

/** The server refuses to drop the unsaved edits of these tables without a confirmation. */
export class UnsavedEdits extends Error {
  constructor(
    message: string,
    readonly tables: string[],
  ) {
    super(message);
  }
}

export class Api {
  constructor(private readonly base: string) {}

  state = () => this.json<State>("state");
  /** `discard` names the tables whose unsaved edits the user gives up. */
  changeProject = (changes: ProjectChanges, discard: string[]) =>
    this.json<State>("project", "PATCH", { changes, discard });
  loadProject = (path: string, discard: string[]) =>
    this.json<State>("project/load", "POST", { path, discard });
  saveProject = (path: string) => this.json<null>("project/save", "POST", { path });
  /** `leaving` keeps the request alive while the page is closed. */
  saveSettings = (settings: Record<string, unknown>, leaving = false) =>
    this.json<null>("project/settings", "PUT", settings, { keepalive: leaving });

  folder = (path: string) => this.json<Folder>(`files?${new URLSearchParams({ path })}`);
  matchVideos = (path: string) =>
    this.json<Record<string, string[]>>(`videos/match?${new URLSearchParams({ path })}`);

  table = (id: string) => this.tableState(`tables/${id}`);
  edit = (id: string, row: number, column: string, value: Id) =>
    this.tableState(`tables/${id}`, "PATCH", { row, column, value });
  /** Take back all edits of a row but the first `keep`. `shown` are the edits on the page. */
  revert = (id: string, row: number, keep: number, shown: Change[]) =>
    this.tableState(`tables/${id}/rows/${row}/revert`, "POST", { keep, shown });
  setDeleted = (id: string, row: number, deleted: boolean) =>
    this.tableState(`tables/${id}/rows/${row}/deleted`, "PUT", deleted);
  addColumn = (id: string, name: string, kind: "text" | "checkbox") =>
    this.tableState(`tables/${id}/columns`, "POST", { name, kind });
  removeLabel = (id: string, column: string, label: string) =>
    this.tableState(`tables/${id}/labels/remove`, "POST", { column, label });
  saveTable = (id: string, path: string) => this.json<State>(`tables/${id}/save`, "POST", { path });

  /** `shown` is the time of the edits that the page offers. */
  restoreBackup = (id: string, shown: string, discard: string[]) =>
    this.tableState(`tables/${id}/backup/restore`, "POST", { shown, discard });
  discardBackup = (id: string, shown: string) =>
    this.json<State>(`tables/${id}/backup?${new URLSearchParams({ shown })}`, "DELETE");

  /** The bytes of a file with tracks from `start` up to `end`. */
  async tracks(id: string, start: number, end: number) {
    const headers = { Range: `bytes=${start}-${end - 1}` };
    const response = await this.request(`tracks/${id}`, { headers });
    const content = await response.arrayBuffer();
    // Some servers ignore the range and send the whole file.
    return new Float32Array(response.status === 206 ? content : content.slice(start, end));
  }

  /** Time of each frame of a video file in seconds. */
  videoTimes = (id: string) => this.numbers(`videos/${id}/times`);
  videoFile = (id: string) => this.url(`videos/${id}/file`);
  /** Raise the error of the server if it cannot send a video file. */
  checkVideo = (id: string) =>
    this.request(`videos/${id}/file`, { headers: { Range: "bytes=0-0" } });

  startClip = (request: ClipRequest) => this.json<ClipState>("clips", "POST", request);
  clip = (id: string) => this.json<ClipState>(`clips/${id}`);
  cancelClip = (id: string) => this.json<null>(`clips/${id}`, "DELETE");
  clipTimes = (id: string) => this.numbers(`clips/${id}/times`);
  /** URL of a clip. With a name, the browser saves the file. */
  clipFile = (id: string, name?: string) =>
    this.url(`clips/${id}/file${name === undefined ? "" : `?${new URLSearchParams({ name })}`}`);

  private url = (path: string) => new URL(`api/${path}`, this.base).href;

  private async numbers(path: string) {
    return new Float64Array(await (await this.request(path)).arrayBuffer());
  }

  private async tableState(path: string, method = "GET", body?: unknown): Promise<TableState> {
    const state = await this.json<TableState>(path, method, body);
    // JSON does not have a notation for `NaN`, the server sends `null`.
    for (const column of state.columns) {
      column.values = column.values.map((value: number | null) => value ?? NaN);
    }
    return state;
  }

  private async json<T>(
    path: string,
    method = "GET",
    body?: unknown,
    options: RequestInit = {},
  ): Promise<T> {
    const response = await this.request(path, {
      ...options,
      method,
      ...(body === undefined
        ? {}
        : { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } }),
    });
    return (await response.json()) as T;
  }

  private async request(path: string, init: RequestInit = {}): Promise<Response> {
    const response = await fetch(this.url(path), init).catch(() => {
      throw new Error("The review interface has lost its server. Is the kernel still running?");
    });
    if (response.ok) return response;
    throw refusal(response, await response.text());
  }
}

/** The error that a refused request raises. */
function refusal({ status, statusText }: Response, text: string): Error {
  let answer: { detail: unknown; tables?: string[] };
  try {
    answer = JSON.parse(text) as typeof answer;
  } catch {
    return new Error(`${status} ${statusText}`);
  }
  // The server of a widget explains its errors. Only an unknown path has this status.
  if (status === 404) {
    return new Error("This page belongs to a server that has ended. Open the interface again.");
  }
  const { detail, tables } = answer;
  const message = typeof detail === "string" ? detail : JSON.stringify(detail);
  if (tables) return new UnsavedEdits(message, tables);
  return status === 409 ? new StaleTable(message) : new Error(message);
}
