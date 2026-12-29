/** Which rows of a table are shown, and in which order. */

import type { Filter, Filters, SortKey, ViewState } from "./api.ts";
import { applyFilters, relabel } from "./filters.ts";
import { entryOf } from "./records.ts";
import type { TableSettings } from "./settings.ts";
import { TIMES, sortRows, toggleSort } from "./table.ts";
import type { Column } from "./table.ts";

/** Height of every row, with the line below it, and of the header in pixels. */
export const ROW_HEIGHT = 45;
const HEADER_HEIGHT = 40;

/** Number of rows below the header that are completely visible. */
export const fittingRows = (height: number) =>
  Math.max(1, Math.floor((height - HEADER_HEIGHT) / ROW_HEIGHT));

/** The table that a view shows. */
interface Table {
  readonly columns: Column[];
  readonly rows: number[];
  readonly settings: { table: TableSettings };
  /** Height for the table in fullscreen mode, or `null` in the page. */
  readonly tableHeight: number | null;
}

export class TableView {
  filters = $state<Filters>({});
  order = $state<SortKey[]>([]);
  private requestedPage = $state(0);
  /** Rows as they were before a change, until the user agrees to apply the filters again. */
  private held = $state.raw<number[] | null>(null);

  readonly filtered = $derived.by(() =>
    applyFilters(
      this.table.columns,
      this.table.rows,
      this.filters,
      this.table.settings.table.filterDependencies,
    ),
  );
  private readonly current = $derived.by(() =>
    sortRows(this.filtered.rows, this.table.columns, this.order),
  );
  readonly rows = $derived(this.held ?? this.current);
  readonly outdated = $derived(this.held !== null);
  private readonly pageSize = $derived.by(() => {
    const { settings, tableHeight } = this.table;
    return tableHeight === null ? settings.table.rowsPerPage : fittingRows(tableHeight);
  });
  readonly lastPage = $derived(Math.max(0, Math.ceil(this.rows.length / this.pageSize) - 1));
  readonly page = $derived(Math.min(this.requestedPage, this.lastPage));
  readonly first = $derived(this.page * this.pageSize);
  readonly shown = $derived(this.rows.slice(this.first, this.first + this.pageSize));

  constructor(private readonly table: Table) {}

  /** Use given filters and a given order. A filter of a hidden column would not be visible. */
  startWith({ filters, order }: ViewState) {
    const { table } = this.table.settings;
    table.hiddenColumns = table.hiddenColumns.filter((key) => !Object.hasOwn(filters, key));
    this.filters = filters;
    this.order = order;
  }

  goTo(page: number) {
    this.requestedPage = Math.max(0, page);
  }

  setFilter(key: string, filter: Filter | undefined) {
    if (filter) this.filters[key] = filter;
    else delete this.filters[key];
    this.update();
    this.requestedPage = 0;
  }

  /** Keep the labels of a filter after the categories of its column have changed. */
  relabel(key: string, before: string[], after: string[]) {
    const filter = entryOf(this.filters, key);
    if (filter?.type !== "values" || before.length === 0) return;
    this.filters[key] = { type: "values", selected: relabel(filter.selected, before, after) };
  }

  /** The limits of these filters are in the unit in which they were entered. */
  clearTimeFilters() {
    for (const key of TIMES) delete this.filters[key];
  }

  /** Show the page that contains a row. */
  show(row: number) {
    this.goTo(Math.floor(this.rows.indexOf(row) / this.pageSize));
  }

  sortBy(key: string, adding: boolean) {
    this.order = toggleSort(this.order, key, adding);
    this.update();
  }

  /** Keep showing the given rows if a change has moved or removed one of them. */
  keep(rows: number[]) {
    const { current } = this;
    const same = current.length === rows.length && rows.every((row, i) => row === current[i]);
    this.held = same ? null : rows;
  }

  /** Apply filters and sorting to the changed table. */
  update() {
    this.held = null;
  }
}
