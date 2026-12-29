/** Filters of a table. The choices of a filter can depend on the active filters of other columns. */

import type { Filter, Filters } from "./api.ts";
import { entryOf } from "./records.ts";
import type { Column } from "./table.ts";

/** Positions of the same labels in other categories, without those that are missing there. */
export const relabel = (selected: number[], before: string[], after: string[]): number[] =>
  selected.map((code) => after.indexOf(before[code]!)).filter((code) => code >= 0);

/** What a filter offers, taken from the rows that pass the filters it depends on. */
export interface Choices {
  /** Different values in ascending order. Empty for a range. */
  values: number[];
  min: number;
  max: number;
  /** Some rows do not have a value. */
  missing: boolean;
}

export interface FilterResult {
  rows: number[];
  choices: Record<string, Choices>;
  active: Set<string>;
}

/** Value at a quantile of sorted numbers, with linear interpolation. */
export function quantile(sorted: ArrayLike<number>, q: number): number {
  const position = q * (sorted.length - 1);
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low]! + (sorted[high]! - sorted[low]!) * (position - low);
}

/** All columns that a column depends on, directly or through others. */
export function allDependencies(
  dependencies: Record<string, string[]>,
  key: string,
  found = new Set<string>(),
): Set<string> {
  for (const other of entryOf(dependencies, key) ?? []) {
    if (found.has(other)) continue;
    found.add(other);
    allDependencies(dependencies, other, found);
  }
  return found;
}

function choicesOf(column: Column, rows: number[]): Choices {
  let min = Infinity;
  let max = -Infinity;
  let missing = false;
  const different = new Set<number>();
  for (const row of rows) {
    const value = column.values[row]!;
    if (Number.isNaN(value)) {
      missing = true;
      continue;
    }
    if (value < min) min = value;
    if (value > max) max = value;
    if (column.selectable) different.add(value);
  }
  if (min > max) return { values: [], min: 0, max: 0, missing };
  return { values: [...different].sort((a, b) => a - b), min, max, missing };
}

/** Number of thousandths. The table shows decimal numbers with three places. */
const thousandths = (value: number) => Math.round(1000 * value);

/**
 * Comparison with the limit of a range. A typed limit is a number as the table shows it, and is
 * compared with the shown values. The slider also has limits between them.
 */
function compareTo(limit: number): (value: number) => number {
  const typed = thousandths(limit) / 1000 === limit;
  return typed ? (value) => thousandths(value) - thousandths(limit) : (value) => value - limit;
}

/**
 * Test for the values that a filter keeps, or `null` if it keeps all of them. A selected value also
 * counts if the choices do not contain it. The table is then empty. Ranges and quantiles do not
 * keep missing values.
 */
function valueTest(
  filter: Filter,
  column: Column,
  rows: number[],
  choices: Choices,
): ((value: number) => boolean) | null {
  if (filter.type === "values") {
    const selected = new Set(filter.selected);
    return selected.size === 0 ? null : (value) => selected.has(value);
  }
  if (filter.type === "range") {
    if (filter.lower === null && filter.upper === null) return null;
    const fromLower = compareTo(filter.lower ?? -Number.MAX_VALUE);
    const fromUpper = compareTo(filter.upper ?? Number.MAX_VALUE);
    const inside = (value: number) => fromLower(value) >= 0 && fromUpper(value) <= 0;
    return !choices.missing && inside(choices.min) && inside(choices.max) ? null : inside;
  }
  if (filter.lower <= 0 && filter.upper >= 1) return null;
  const known = rows.map((row) => column.values[row]!).filter((value) => !Number.isNaN(value));
  if (known.length === 0) return () => false;
  const sorted = Float64Array.from(known).sort();
  const lower = quantile(sorted, filter.lower);
  const upper = quantile(sorted, filter.upper);
  return (value) => value >= lower && value <= upper;
}

/** Apply filters to `rows` and collect the choices of the filter of each column. */
export function applyFilters(
  columns: Column[],
  rows: number[],
  filters: Filters,
  dependencies: Record<string, string[]>,
): FilterResult {
  const byKey = new Map(columns.map((column) => [column.key, column]));
  const kept = new Map<string, Set<number> | null>();
  const choices: Record<string, Choices> = {};

  const evaluate = (column: Column): Set<number> | null => {
    const known = kept.get(column.key);
    if (known !== undefined) return known;
    // An entry before the recursion ends it if the dependencies contain a circle.
    kept.set(column.key, null);
    const limits = (entryOf(dependencies, column.key) ?? [])
      .map((key) => byKey.get(key))
      .flatMap((other) => (other ? [evaluate(other)] : []))
      .filter((set) => set !== null);
    const candidates = limits.length
      ? rows.filter((row) => limits.every((set) => set.has(row)))
      : rows;
    const offered = choicesOf(column, candidates);
    choices[column.key] = offered;
    const filter = entryOf(filters, column.key);
    const test = filter ? valueTest(filter, column, candidates, offered) : null;
    // From all rows. A column does not depend on the dependencies of its dependencies.
    const result = test && new Set(rows.filter((row) => test(column.values[row]!)));
    kept.set(column.key, result);
    return result;
  };

  columns.forEach(evaluate);
  const sets = [...kept.values()].filter((set) => set !== null);
  return {
    rows: rows.filter((row) => sets.every((set) => set.has(row))),
    choices,
    active: new Set([...kept].flatMap(([key, set]) => (set ? [key] : []))),
  };
}
