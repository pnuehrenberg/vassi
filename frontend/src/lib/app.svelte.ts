/** State of the widget that several views share. */

import { Api, StaleTable, UnsavedEdits } from "./api.ts";
import type {
  Change,
  ColumnData,
  GroupState,
  Id,
  ProjectChanges,
  State,
  TableState,
} from "./api.ts";
import { readSettings } from "./settings.ts";
import type { Settings, TimeUnit } from "./settings.ts";
import { buildColumns, cellValue } from "./table.ts";
import type { Column } from "./table.ts";
import { TableView } from "./tableview.svelte.ts";

/** One file of a video. Its first frame has the number `first` in the video of the group. */
export interface VideoPart {
  id: string;
  first: number;
  times: Float64Array;
}

export class App {
  readonly api: Api;
  state = $state.raw<State | null>(null);
  settings: Settings = $state(readSettings({}));
  error = $state<string | null>(null);
  tableName = $state<string | null>(null);
  /** Address of the open table. It belongs to the rows in `data`, and `state` can be newer. */
  tableId = $state.raw<string>();
  data = $state.raw<ColumnData[]>([]);
  /** Edits of the open table by row. */
  history = $state.raw<Record<number, Change[]>>({});
  /** Rows of the open table that will be left out when it is saved. */
  deleted = $state.raw(new Set<number>());
  /** Tables with changes that were not saved to a file. */
  edited = $state<Record<string, boolean>>({});
  /** Times of unsaved edits from other sessions, by table. */
  backups = $state<Record<string, string | null>>({});
  /** Filters, order and page of the open table. */
  view = $state.raw(new TableView(this));
  /** Height for the table in fullscreen mode, or `null` in the page. */
  tableHeight = $state<number | null>(null);
  /** Asks whether the unsaved edits of these tables can be dropped. */
  question = $state.raw<{ tables: string[]; answer: (agreed: boolean) => void } | null>(null);
  /** Folder that the file dialogs show first. */
  folder = $state("");
  /** Ids of the video files that the browser cannot play. */
  readonly unsupported = new Set<string>();
  /** Last request that reads or changes a table. */
  private last: Promise<unknown> = Promise.resolve();
  private times = new Map<string, Promise<Float64Array>>();
  /** The settings that the server has, as text. */
  private knownSettings = "";

  /** Hide everything that needs a server: edits, files, downloads and converted videos. */
  readonly readOnly = $derived(this.state?.read_only ?? false);
  readonly groups = $derived(new Map(this.state?.groups.map((group) => [`${group.id}`, group])));
  readonly rates = $derived.by(() => {
    const group = this.data.find(({ key }) => key === "group");
    if (!group) return [];
    const rate = (value: number) =>
      this.group(group.categories[value] ?? value)?.video?.rate ?? this.settings.render.frameRate;
    const known = new Map([...new Set(group.values)].map((value) => [value, rate(value)]));
    return group.values.map((value) => known.get(value)!);
  });
  readonly columns = $derived(buildColumns(this.data, this.settings.table.timeUnit, this.rates));
  /** The columns that the table shows. */
  readonly shownColumns = $derived(
    this.columns.filter(({ key }) => !this.settings.table.hiddenColumns.includes(key)),
  );
  readonly categories = $derived(this.data.find(({ key }) => key === "category")?.categories ?? []);
  readonly rows = $derived(Array.from(this.data[0]?.values ?? [], (_, row) => row));

  constructor(base: string) {
    this.api = new Api(base);
  }

  group(id: Id): GroupState | undefined {
    return this.groups.get(`${id}`);
  }

  /** The files of a video with the times of their frames. */
  async videoParts(group: GroupState): Promise<VideoPart[]> {
    const files = group.video?.files ?? [];
    const times = await Promise.all(files.map((id) => this.videoTimes(id)));
    let first = 0;
    return files.map((id, index) => {
      const part = { id, first, times: times[index]! };
      first += part.times.length;
      return part;
    });
  }

  private videoTimes(id: string): Promise<Float64Array> {
    const known = this.times.get(id);
    if (known) return known;
    const times = this.api.videoTimes(id);
    this.times.set(id, times);
    times.catch(() => this.times.delete(id));
    return times;
  }

  /** Stored value of a cell, for times in frames, or `undefined` if there is none. */
  value(key: string, row: number): Id | undefined {
    const data = this.data.find((column) => column.key === key);
    const value = data && cellValue(data, row);
    return Number.isNaN(value) ? undefined : value;
  }

  /** The settings, if this page has changed them since the server has received or sent them. */
  changedSettings(): Record<string, unknown> | undefined {
    const settings = { ...$state.snapshot(this.settings) };
    const changed = JSON.stringify(settings) !== this.knownSettings;
    return changed && this.state !== null && !this.readOnly ? settings : undefined;
  }

  /** The server keeps changed settings, so that they are still there after a reload. */
  async saveSettings(leaving = false) {
    const settings = this.changedSettings();
    if (!settings) return;
    this.knownSettings = JSON.stringify(settings);
    await this.api.saveSettings(settings, leaving);
  }

  /** Answers would arrive in any order if several requests about tables ran at once. */
  private inOrder<T>(request: () => Promise<T>): Promise<T> {
    const result = this.last.then(request);
    this.last = result.catch(() => undefined);
    return result;
  }

  /** Run a request of the user and show its error. The result is `null` if it failed. */
  async attempt<T>(request: () => Promise<T>): Promise<{ result: T } | null> {
    this.error = null;
    try {
      return { result: await request() };
    } catch (error) {
      this.explain(error);
      return null;
    }
  }

  private explain(error: unknown) {
    if (error instanceof StaleTable) void this.loadAgain(error.message);
    else this.error = errorText(error);
  }

  /** Show the current state after the server has refused a request of an outdated page. */
  private async loadAgain(reason: string) {
    await this.start();
    this.error ??= reason;
  }

  async start() {
    const loaded = await this.attempt(() => this.api.state());
    if (loaded) await this.receive(loaded.result);
  }

  /**
   * Run a request that the server refuses if unsaved edits would be lost. The user then decides
   * about them. The result is `null` if the request failed or the user keeps the edits.
   */
  private async replace<T>(
    request: (discard: string[]) => Promise<T>,
    discard: string[] = [],
  ): Promise<{ result: T } | null> {
    this.error = null;
    try {
      return { result: await this.inOrder(() => request(discard)) };
    } catch (error) {
      if (!(error instanceof UnsavedEdits)) {
        this.explain(error);
        return null;
      }
      const { tables } = error;
      const agreed = await new Promise<boolean>((answer) => (this.question = { tables, answer }));
      this.question = null;
      return agreed ? this.replace(request, [...discard, ...tables]) : null;
    }
  }

  /** Open or close files. The server knows the current ones, which another view can have changed. */
  async open(changes: ProjectChanges): Promise<boolean> {
    const settings = this.changedSettings();
    const opened = await this.replace((discard) =>
      this.api.changeProject({ ...changes, settings }, discard),
    );
    if (opened) await this.receive(opened.result);
    return opened !== null;
  }

  async load(path: string): Promise<boolean> {
    const loaded = await this.replace((discard) => this.api.loadProject(path, discard));
    if (loaded) await this.receive(loaded.result);
    return loaded !== null;
  }

  /** Open a table. `keepView` keeps its filters, order and page. */
  selectTable(name: string | null, keepView = false): Promise<void> {
    return this.inOrder(async () => {
      const id = name === null ? undefined : this.state?.tables[name]?.id;
      const loaded = id === undefined ? null : await this.attempt(() => this.api.table(id));
      const before = this.data;
      this.show(loaded ? id : undefined, loaded?.result);
      this.tableName = name;
      if (!keepView) {
        this.view = new TableView(this);
        return;
      }
      for (const { key, categories } of this.data) {
        const old = before.find((column) => column.key === key);
        if (old) this.view.relabel(key, old.categories, categories);
      }
      this.view.update();
    });
  }

  private show(id?: string, table?: TableState) {
    this.tableId = id;
    this.data = table?.columns ?? [];
    this.history = table?.history ?? {};
    this.deleted = new Set(table?.deleted);
  }

  /** Store a value, for times in frames. The result is an error message, or `null`. */
  edit(column: Column, row: number, value: Id): Promise<string | null> {
    return this.change((id) => this.api.edit(id, row, column.key, value));
  }

  /** Take back all edits of a row but the first `keep`. */
  revert(row: number, keep: number): Promise<string | null> {
    return this.change((id) => this.api.revert(id, row, keep, this.history[row] ?? []));
  }

  setDeleted(row: number, deleted: boolean): Promise<string | null> {
    return this.change((id) => this.api.setDeleted(id, row, deleted));
  }

  addColumn(title: string, kind: "text" | "checkbox"): Promise<string | null> {
    return this.change((id) => this.api.addColumn(id, title, kind));
  }

  /** Remove an unused label from the choices of a column. */
  removeLabel(column: Column, label: string): Promise<string | null> {
    return this.change((id) => this.api.removeLabel(id, column.key, label));
  }

  async saveTable(path: string): Promise<boolean> {
    const { tableName: name, tableId: id } = this;
    if (name === null || id === undefined) return false;
    // Edits that were made before have to be in the file.
    const saved = await this.inOrder(() => this.attempt(() => this.api.saveTable(id, path)));
    if (!saved) return false;
    this.state = saved.result;
    this.edited[name] = false;
    // Backups belong to the content of the file, which is different now.
    this.backups[name] = saved.result.tables[name]?.backup ?? null;
    // The rows have other numbers if some were deleted, also in another view.
    if (saved.result.tables[name]?.id !== id) await this.selectTable(name, true);
    return true;
  }

  /** Restore the unsaved edits that are offered. */
  async restoreBackup(shown: string): Promise<void> {
    const { tableName: name, tableId: id, view } = this;
    if (name === null || id === undefined) return;
    const restored = await this.replace((discard) => this.api.restoreBackup(id, shown, discard));
    if (!restored) return;
    this.backups[name] = null;
    if (view === this.view) {
      // The answer contains the whole table. Columns that were added before are not in it.
      const keys = new Set(restored.result.columns.map(({ key }) => key));
      this.data = this.data.filter(({ key }) => keys.has(key));
      this.history = {};
      view.update();
    }
    this.applyChange(name, view, restored.result);
  }

  /** Delete the unsaved edits that are offered. There can be older ones from further sessions. */
  async discardBackup(shown: string) {
    const { tableName: name, tableId: id } = this;
    if (name === null || id === undefined) return;
    const discarded = await this.attempt(() => this.api.discardBackup(id, shown));
    if (discarded) this.backups[name] = discarded.result.tables[name]?.backup ?? null;
  }

  setTimeUnit(unit: TimeUnit) {
    this.settings.table.timeUnit = unit;
    this.view.clearTimeFilters();
  }

  private change(request: (id: string) => Promise<TableState>): Promise<string | null> {
    // The number of a row belongs to the table that is open before the request waits for others.
    const { tableName, tableId, view } = this;
    if (tableName === null || tableId === undefined) return Promise.resolve("open a table first");
    return this.inOrder(async () => {
      try {
        const changed = await request(tableId);
        const before = view.rows;
        this.applyChange(tableName, view, changed);
        if (view === this.view) view.keep(before);
      } catch (error) {
        if (!(error instanceof StaleTable)) return errorText(error);
        void this.loadAgain(
          `Your last edit was not stored, because ${error.message}. The table shows them now.`,
        );
      }
      return null;
    });
  }

  private applyChange(name: string, view: TableView, changed: TableState) {
    const { columns, history, deleted, edited } = changed;
    this.edited[name] = edited;
    // Another table can have been opened in the meantime.
    if (view !== this.view) return;
    const replaced = new Map(columns.map((column) => [column.key, column]));
    const known = this.data.map((column) => {
      const current = replaced.get(column.key) ?? column;
      if (current !== column) view.relabel(column.key, column.categories, current.categories);
      replaced.delete(column.key);
      return current;
    });
    this.data = [...known, ...replaced.values()];
    this.history = { ...this.history, ...history };
    this.deleted = new Set(deleted);
  }

  private async receive(state: State) {
    const before = this.state?.project;
    const { timeUnit } = this.settings.table;
    this.state = state;
    this.folder ||= state.folder;
    this.settings = readSettings(state.project.settings);
    this.knownSettings = JSON.stringify($state.snapshot(this.settings));
    if (this.settings.table.timeUnit !== timeUnit) this.view.clearTimeFilters();
    const tables = Object.entries(state.tables);
    this.edited = Object.fromEntries(tables.map(([name, { edited }]) => [name, edited]));
    this.backups = Object.fromEntries(tables.map(([name, { backup }]) => [name, backup]));
    const names = Object.keys(state.tables);
    const current = this.tableName;
    if (current === null || !names.includes(current)) {
      await this.selectTable(state.view?.table ?? names[0] ?? null);
      if (state.view) this.view.startWith(state.view);
      return;
    }
    const { tracks, observations } = state.project;
    const same =
      before?.tracks === tracks && before.observations[current] === observations[current];
    await this.selectTable(current, same);
  }
}

export const errorText = (error: unknown) => (error instanceof Error ? error.message : `${error}`);
