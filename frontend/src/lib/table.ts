/** Columns of a table of observations, with derived columns and time units. */

import type { ColumnData, Id, SortKey } from "./api.ts";
import { plainNotation } from "./numbers.ts";
import type { Notation } from "./numbers.ts";
import type { TimeUnit } from "./settings.ts";
import { formatTime, timeNotation, unitsOf } from "./time.ts";

/** A checkbox can always be changed. In other columns, `True` and `False` are labels. */
export type Kind = "int" | "float" | "category" | "checkbox";

export interface Column {
  key: string;
  title: string;
  kind: Kind;
  /** Numbers, or positions in `categories`. */
  values: ArrayLike<number>;
  categories: string[];
  /** The filter selects values instead of a range. */
  selectable: boolean;
  editable: boolean;
  /** Factor from the stored to the shown value of each row, for times. */
  factors: ArrayLike<number> | null;
  /** Number of units in the text of each row, for times as hh:mm:ss.mmm. */
  units: ArrayLike<number> | null;
}

/** Key of the column with the row numbers. A file can have a column with the name "index". */
export const INDEX = "\u0000index";
export const IDENTITY = ["group", "actor", "recipient"];
export const TIMES = ["start", "stop", "duration"];
const UNIT_SUFFIX: Record<TimeUnit, string> = { frames: "", seconds: " (s)", time: "" };

/** Quantities are aligned at their last digit. The numbers of rows and individuals are names. */
export const isQuantity = ({ key, kind }: Column) =>
  (kind === "int" || kind === "float") && key !== INDEX && !IDENTITY.includes(key);

export function columnTitle(key: string, unit: TimeUnit): string {
  if (key === INDEX) return "Index";
  const words = key.replace(/_min$/, " (min)").replace(/_s$/, " (s)").replaceAll("_", " ");
  const suffix = TIMES.includes(key) ? UNIT_SUFFIX[unit] : "";
  return words.charAt(0).toUpperCase() + words.slice(1) + suffix;
}

const isCheckbox = (categories: string[]) =>
  categories.length > 0 && categories.every((label) => label === "False" || label === "True");

/** For each row, the number of units that the longest time in its group needs. */
export function groupUnits(data: ColumnData[], rates: number[]): number[] {
  const groups = data.find(({ key }) => key === "group")?.values ?? [];
  const units = new Map<number, number>();
  for (const { values } of data.filter(({ key, kind }) => TIMES.includes(key) && kind === "int")) {
    values.forEach((value, row) => {
      const group = groups[row]!;
      units.set(group, Math.max(units.get(group) ?? 1, unitsOf(value / rates[row]!)));
    });
  }
  return groups.map((group) => units.get(group) ?? 1);
}

/** The columns of a table, with an index and, if it is missing, the duration in frames. */
export function buildColumns(data: ColumnData[], unit: TimeUnit, rates: number[]): Column[] {
  const factors = unit === "frames" ? null : rates.map((rate) => 1 / rate);
  const units = unit === "time" ? groupUnits(data, rates) : null;
  const build = ({ key, kind, categories, values, editable }: ColumnData): Column => {
    // Only whole numbers are frames.
    const time = TIMES.includes(key) && kind === "int" ? factors : null;
    const label = kind === "category";
    const checkbox = editable && isCheckbox(categories);
    const named = IDENTITY.includes(key);
    return {
      key,
      title: columnTitle(key, unit),
      kind: checkbox ? "checkbox" : time ? "float" : named && !label ? "int" : kind,
      values: time ? values.map((value, row) => value * time[row]!) : values,
      categories,
      selectable: label || named,
      editable,
      factors: time,
      units: time && units,
    };
  };
  const rows = data[0]?.values.length ?? 0;
  const computed = { kind: "int" as const, categories: [], editable: false };
  const columns = [
    build({ ...computed, key: INDEX, values: Array.from({ length: rows }, (_, row) => row) }),
    ...data.map(build),
  ];
  const start = data.find(({ key }) => key === "start")?.values;
  const stop = data.find(({ key }) => key === "stop")?.values;
  if (start && stop && !data.some(({ key }) => key === "duration")) {
    const values = stop.map((value, row) => value - start[row]! + 1);
    const position = columns.findIndex(({ key }) => key === "stop") + 1;
    const duration = build({ ...computed, key: "duration", values });
    columns.splice(position, 0, duration);
  }
  return columns;
}

/** The value of a row as it is stored in the table: a number or a label. */
export function cellValue(column: Pick<Column, "categories" | "values">, row: number): Id {
  const value = column.values[row]!;
  return column.categories.length > 0 ? column.categories[value]! : value;
}

/** Labels without a row. The empty one is not among them, because it is the way to clear a cell. */
export function unusedLabels({ categories, values }: Pick<Column, "categories" | "values">) {
  const used = new Set(Array.from(values));
  return categories.filter((label, code) => label !== "" && !used.has(code));
}

/** Text of a value in the shown unit. */
export function formatValue({ kind, units }: Column, row: number, value: Id): string {
  if (typeof value !== "number") return value;
  if (Number.isNaN(value)) return "";
  if (units) return formatTime(value, units[row]!);
  return kind === "float" ? value.toFixed(3) : `${value}`;
}

export const formatCell = (column: Column, row: number): string =>
  formatValue(column, row, cellValue(column, row));

/** How the editor of a cell writes numbers. A time is always the time of the nearest frame. */
export function inputNotation({ kind, factors, units }: Column, row: number): Notation {
  if (!factors) return plainNotation(kind === "int");
  const factor = factors[row]!;
  const notation = units ? timeNotation(units[row]!, factor) : plainNotation(false, 3);
  const nearest = (time: number) => Math.round(time / factor) * factor;
  return {
    ...notation,
    parse: (text) => nearest(notation.parse(text)),
    format: (time, like) => notation.format(nearest(time), like),
  };
}

/** Change of the shown value for one step up or down. A time changes by one frame. */
export function inputStep(column: Column, row: number): number {
  return column.factors?.[row] ?? (column.kind === "int" ? 1 : 0.01);
}

/** The value to store for an input, or an explanation why the input is not valid. */
export function parseInput(
  column: Column,
  row: number,
  input: string,
): { value: Id } | { error: string } {
  if (column.kind === "category" || column.kind === "checkbox") return { value: input };
  const number = inputNotation(column, row).parse(input);
  if (!Number.isFinite(number)) {
    return {
      error: column.units ? "Input must be a time, as 1:23.456." : "Input must be numeric.",
    };
  }
  if (column.factors) return { value: Math.round(number / column.factors[row]!) };
  if (column.kind === "int" && !Number.isInteger(number)) {
    return { error: "Input must be a whole number." };
  }
  return { value: number };
}

/**
 * Sort rows by several columns. Labels are compared as text, with numbers in them by value.
 * Missing numbers come last.
 */
export function sortRows(rows: number[], columns: Column[], order: SortKey[]): number[] {
  const compare = new Intl.Collator("en", { numeric: true }).compare;
  const keys = order.flatMap(({ key, descending }) => {
    const column = columns.find((candidate) => candidate.key === key);
    if (!column) return [];
    const ranks = column.categories.map((_, code) => code);
    if (column.categories.length > 0) {
      const sorted = ranks.toSorted((a, b) =>
        compare(column.categories[a]!, column.categories[b]!),
      );
      sorted.forEach((code, rank) => (ranks[code] = rank));
    }
    const rank = (row: number) => ranks[column.values[row]!] ?? column.values[row]!;
    return [{ rank: ranks.length > 0 ? rank : (row: number) => column.values[row]!, descending }];
  });
  return rows.toSorted((a, b) => {
    for (const { rank, descending } of keys) {
      const [first, second] = [rank(a), rank(b)];
      const missing = Number(Number.isNaN(first)) - Number(Number.isNaN(second));
      if (missing !== 0) return missing;
      const difference = first - second;
      if (difference) return descending ? -difference : difference;
    }
    return a - b;
  });
}

/**
 * The next sort order after a click on a header. The column goes from ascending to descending to
 * unsorted. The other columns only stay in the order with `adding`.
 */
export function toggleSort(order: SortKey[], key: string, adding: boolean): SortKey[] {
  const alone = order.length === 1 && order[0]?.key === key;
  const kept = adding || alone ? order : [];
  const current = kept.find((entry) => entry.key === key);
  if (!current) return [...kept, { key, descending: false }];
  if (current.descending) return kept.filter((entry) => entry !== current);
  return kept.map((entry) => (entry === current ? { key, descending: true } : entry));
}
