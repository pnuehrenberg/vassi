import { describe, expect, test } from "vitest";
import type { ColumnData } from "./api.ts";
import { allDependencies, applyFilters, quantile, relabel } from "./filters.ts";
import type { Filter, Filters } from "./api.ts";
import { clipOverlay, clipSize } from "./clips.ts";
import { hexToHsv, hsvToHex } from "./color.ts";
import { isNumberStart, rangeStep } from "./numbers.ts";
import { activeLabels, boundingRegion, labelSpans, lighten, padRegion } from "./overlay.ts";
import { findMatches } from "./search.ts";
import { defaultSettings, drawnKeypoints, readSettings } from "./settings.ts";
import {
  INDEX,
  buildColumns,
  columnTitle,
  formatCell,
  inputNotation,
  parseInput,
  sortRows,
  toggleSort,
  unusedLabels,
} from "./table.ts";
import { fittingRows } from "./tableview.svelte.ts";
import { formatTime, overtype, parseTime, timeNotation, timeParts } from "./time.ts";
import { middleOfFrame, nearestFrame } from "./timeline.ts";

const data: ColumnData[] = [
  {
    key: "group",
    kind: "category",
    categories: ["b", "a10", "a9"],
    editable: false,
    values: [0, 0, 1, 1, 2, 2],
  },
  { key: "actor", kind: "int", categories: [], editable: false, values: [1, 2, 1, 3, 1, 4] },
  { key: "start", kind: "int", categories: [], editable: true, values: [0, 30, 60, 90, 120, 150] },
  { key: "stop", kind: "int", categories: [], editable: true, values: [29, 44, 60, 119, 179, 299] },
  {
    key: "score",
    kind: "float",
    categories: [],
    editable: true,
    values: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
  },
  {
    key: "valid",
    kind: "category",
    categories: ["False", "True"],
    editable: true,
    values: [0, 1, 0, 0, 0, 0],
  },
];
const rates = [30, 30, 30, 30, 60, 60];
const rows = [0, 1, 2, 3, 4, 5];
const columns = buildColumns(data, "frames", rates);
const column = (key: string, from = columns) => from.find((candidate) => candidate.key === key)!;

describe("timeline", () => {
  const times = [0.1, 0.2, 0.4, 0.45];
  test("the nearest frame is found at any time within half a step", () => {
    expect([0, 0.14, 0.16, 0.31, 0.42, 0.44, 9].map((time) => nearestFrame(times, time))).toEqual([
      0, 0, 1, 2, 2, 3, 3,
    ]);
  });
  test("the middle of a frame lies before the next frame", () => {
    expect(middleOfFrame(times, 1)).toBeCloseTo(0.3);
    expect(middleOfFrame(times, 3)).toBeCloseTo(0.475);
    expect(middleOfFrame([0.5], 0)).toBe(0.5);
  });
});

describe("table", () => {
  test("titles", () => {
    expect(columnTitle("mean_probability", "seconds")).toBe("Mean probability");
    expect(columnTitle("start", "seconds")).toBe("Start (s)");
    expect(columnTitle("duration_s", "frames")).toBe("Duration (s)");
  });
  test("duration follows stop and counts both ends", () => {
    expect(columns.map(({ key }) => key)).toEqual([
      ...[INDEX, "group", "actor", "start", "stop", "duration", "score", "valid"],
    ]);
    expect(column("duration").values).toEqual([30, 15, 1, 30, 60, 150]);
  });
  test("times are shown with the frame rate of each row and stored in frames", () => {
    const seconds = buildColumns(data, "seconds", rates);
    expect(formatCell(column("start", seconds), 3)).toBe("3.000");
    expect(formatCell(column("start", seconds), 4)).toBe("2.000");
    expect(parseInput(column("start", seconds), 4, "2.51")).toEqual({ value: 151 });
  });
  test("a formatted time has the units that the longest time of its group needs", () => {
    const long = data.map((entry) =>
      entry.key === "stop" ? { ...entry, values: [29, 1799, 1800, 119, 179, 216000] } : entry,
    );
    const start = column("start", buildColumns(long, "time", rates));
    expect(rows.map((row) => formatCell(start, row))).toEqual([
      ...["00.000", "01.000", "00:02.000", "00:03.000", "00:00:02.000", "00:00:02.500"],
    ]);
    expect(formatTime(3725.0004, 1)).toBe("01:02:05.000");
    expect(formatTime(59.9999, 1)).toBe("01:00.000");
    expect(parseInput(start, 2, "1:02.51")).toEqual({ value: 1875 });
    expect(parseInput(start, 2, "62.51")).toEqual({ value: 1875 });
    expect(parseInput(start, 2, "1:")).toEqual({ error: "Input must be a time, as 1:23.456." });
  });
  test("steps between frames do not add up the error of rounding", () => {
    for (const unit of ["seconds", "time"] as const) {
      const start = column("start", buildColumns(data, unit, rates));
      const notation = inputNotation(start, 0);
      let text = notation.format(0);
      for (let step = 0; step < 200; step++) text = notation.format(notation.parse(text) + 1 / 30);
      expect(parseInput(start, 0, text)).toEqual({ value: 200 });
    }
  });
  test("typed digits replace those of a time, which is valid after every key", () => {
    /** The text after some keys, with the cursor as "|". At the start, everything is selected. */
    const type = (text: string, keys: string, start = 0, end = text.length) => {
      let edited = { text, caret: start };
      for (const [index, key] of [...keys].entries()) {
        const { caret } = edited;
        const range = index === 0 ? [start, end] : [caret, caret];
        const input = key === "<" ? { forward: false } : key === ">" ? { forward: true } : key;
        edited = overtype(edited.text, range[0]!, range[1]!, input);
        expect(parseTime(edited.text)).not.toBeNaN();
        expect(formatTime(parseTime(edited.text), edited.text.split(":").length)).toBe(edited.text);
      }
      return `${edited.text.slice(0, edited.caret)}|${edited.text.slice(edited.caret)}`;
    };
    expect(type("04:43.250", "1")).toBe("1|0:00.000");
    expect(type("04:43.250", "123456789")).toBe("12:34.567|");
    // Minutes and seconds end at 59. A 7 is their second digit.
    expect(type("04:43.250", "775")).toBe("07:07.5|00");
    expect(type("00:00:00.000", "75")).toBe("75|:00:00.000");
    expect(type("04:43.250", "1:2.5")).toBe("01:02.5|00");
    expect(type("04:43.250", "1:2,5")).toBe("01:02.5|00");
    // The colon tells that the digits before it are minutes, or hours.
    expect(type("02.500", "1:02.5")).toBe("01:02.5|00");
    expect(type("02.500", "1:2:3.4")).toBe("01:02:03.4|00");
    // Other keys, and digits after the end, do not change the time.
    expect(type("04:43.250", "a-", 3, 3)).toBe("04:|43.250");
    expect(type("04:43.250", "9", 9, 9)).toBe("04:43.250|");
    expect(type("04:43.250", "9", 1, 1)).toBe("09|:43.250");
    // Deleted digits become zero.
    expect(type("04:43.250", "<")).toBe("|00:00.000");
    expect(type("04:43.250", "<<", 4, 4)).toBe("0|0:03.250");
    expect(type("04:43.250", ">>", 1, 1)).toBe("00:0|3.250");
    expect(type("04:43.250", "<", 0, 0)).toBe("|04:43.250");
    // A pasted time replaces everything, other text does not.
    const paste = (text: string) => overtype("04:43.250", 0, 0, text).text;
    expect(["1:2.5", "83.4", "1:02:03", "1:75", "x12"].map(paste)).toEqual([
      ...["01:02.500", "01:23.400", "01:02:03.000", "04:43.250", "04:43.250"],
    ]);
    expect(overtype("", 0, 0, "7")).toEqual({ text: "07.000", caret: 2 });
  });
  test("a time has parts of different sizes", () => {
    expect(timeParts("01:04:43.917", 0.1)).toEqual([
      { start: 0, end: 2, size: 3600 },
      { start: 3, end: 5, size: 60 },
      { start: 6, end: 8, size: 1 },
      { start: 9, end: 12, size: 0.1 },
    ]);
    expect(timeParts("43.917", 0.1).map(({ size }) => size)).toEqual([1, 0.1]);
    // The form of the text stays if the time does not need its first part anymore.
    expect(timeNotation(1, 0.1).format(2.5, "01:02.500")).toBe("00:02.500");
  });
  test("an edited time is written as the time of a frame", () => {
    const film = buildColumns(
      data,
      "time",
      rates.map(() => 30000 / 1001),
    );
    const { format, parse } = inputNotation(column("start", film), 0);
    expect(format(283.9)).toBe("04:43.884");
    expect(format(parse(format(283.884 + 60)) - 60)).toBe("04:43.884");
  });
  test("a filter compares times as they are shown", () => {
    const film = buildColumns(
      data,
      "time",
      rates.map(() => 30000 / 1001),
    );
    const start = column("start", film);
    const [row] = rows.filter((candidate) => formatCell(start, candidate) !== "00.000");
    const limit = parseTime(formatCell(start, row!));
    expect(limit).not.toBe(start.values[row!]);
    const filters = { start: { type: "range" as const, lower: limit, upper: limit } };
    const shown = rows.filter((other) => formatCell(start, other) === formatCell(start, row!));
    expect(applyFilters(film, rows, filters, {}).rows).toEqual(shown);
  });
  test("a filter compares decimal numbers as they are shown, or with the limits of its slider", () => {
    const values = [1 / 3, 2 / 3, 0.0004, 0.0006];
    const score = { key: "score", kind: "float" as const, categories: [], editable: true, values };
    const columns = buildColumns([score], "frames", []);
    const kept = (lower: number | null, upper: number | null) =>
      applyFilters(columns, [0, 1, 2, 3], { score: { type: "range", lower, upper } }, {}).rows;
    expect(kept(0.667, null)).toEqual([1]);
    expect(kept(null, 0.333)).toEqual([0, 2, 3]);
    expect(kept(0.00045, 0.00065)).toEqual([3]);
  });
  test("a step of the milliseconds is a frame at any rate", () => {
    for (const rate of [1, 2, 5, 25]) {
      const [start] = buildColumns(
        data,
        "time",
        rates.map(() => rate),
      ).filter(({ key }) => key === "start");
      const notation = inputNotation(start!, 1);
      const size = "parts" in notation && notation.parts("00:10.000").at(-1)!.size;
      expect(notation.format(10 + Number(size))).toBe(formatTime(10 + 1 / rate, 1));
    }
  });
  test("ids are names, and only whole numbers are frames", () => {
    const recipient = {
      key: "recipient",
      kind: "float" as const,
      categories: [],
      editable: true,
      values: [1, NaN],
    };
    const duration = { ...recipient, key: "duration", values: [1, 2.5] };
    const columns = buildColumns([recipient, duration], "seconds", [30, 30]);
    const texts = (key: string) =>
      [0, 1].map((row) =>
        formatCell(
          columns.find((column) => column.key === key)!,
          row,
        ),
      );
    expect([texts("recipient"), texts("duration")]).toEqual([
      ["1", ""],
      ["1.000", "2.500"],
    ]);
  });
  test("times are not negative", () => {
    expect(formatTime(-1 / 30, 1)).toBe("00.000");
  });
  test("only numbers of the type of the column can be typed", () => {
    const accepted = (whole: boolean) => texts.filter((text) => isNumberStart(text, whole));
    const texts = ["", "-", "-12", "1.", "1.5", ".5", "1e-3", "e", "1a", "1,5", "1.5.2", "--1"];
    expect(accepted(true)).toEqual(["", "-", "-12"]);
    expect(accepted(false)).toEqual(["", "-", "-12", "1.", "1.5", ".5", "1e-3"]);
  });
  test("labels without a row are unused, but an empty text can always be chosen", () => {
    const categories = ["", "a", "b", "c"];
    expect(unusedLabels({ categories, values: [2, 2, 3] })).toEqual(["a"]);
  });
  test("group, actor and computed columns cannot be edited", () => {
    const locked = columns.filter(({ editable }) => !editable).map(({ key }) => key);
    expect(locked).toEqual([INDEX, "group", "actor", "duration"]);
  });
  test("only a column that can be edited has checkboxes", () => {
    const labels = { kind: "category" as const, categories: ["False", "True"], values: [0, 1] };
    const columns = buildColumns(
      [
        { ...labels, key: "valid", editable: true },
        { ...labels, key: "true_category", editable: false },
      ],
      "frames",
      [],
    );
    expect(columns.slice(1).map(({ kind }) => kind)).toEqual(["checkbox", "category"]);
  });
  test("invalid inputs are explained", () => {
    expect(parseInput(column("actor"), 0, "1.5")).toEqual({
      error: "Input must be a whole number.",
    });
    expect(parseInput(column("score"), 0, "x")).toEqual({ error: "Input must be numeric." });
    expect(parseInput(column("group"), 0, "1.5")).toEqual({ value: "1.5" });
  });
  test("rows are sorted by several columns, labels by the numbers in them", () => {
    const order = [
      { key: "group", descending: false },
      { key: "start", descending: true },
    ];
    expect(sortRows(rows, columns, order)).toEqual([5, 4, 3, 2, 1, 0]);
  });
  test("missing numbers come last, and a file can have a column with the name index", () => {
    const some = buildColumns(
      [
        { key: "index", kind: "int", categories: [], editable: true, values: [7, 8, 9] },
        { key: "score", kind: "float", categories: [], editable: true, values: [NaN, 0.2, 0.1] },
      ],
      "frames",
      [],
    );
    expect(some.map(({ key }) => key)).toEqual([INDEX, "index", "score"]);
    const by = (descending: boolean) => sortRows([0, 1, 2], some, [{ key: "score", descending }]);
    expect([by(false), by(true)]).toEqual([
      [2, 1, 0],
      [1, 2, 0],
    ]);
    expect(formatCell(column("score", some), 0)).toBe("");
    const { choices } = applyFilters(some, [0, 1, 2], {}, {});
    expect(choices["score"]).toMatchObject({ min: 0.1, max: 0.2 });
  });
  test("a header goes from ascending to descending to unsorted", () => {
    const up = toggleSort([], "a", false);
    const down = toggleSort(up, "a", false);
    expect(up).toEqual([{ key: "a", descending: false }]);
    expect(down).toEqual([{ key: "a", descending: true }]);
    expect(toggleSort(down, "a", false)).toEqual([]);
  });
  test("other columns only stay in the order when a column is added", () => {
    const both = [
      { key: "a", descending: true },
      { key: "b", descending: false },
    ];
    expect(toggleSort(both.slice(0, 1), "b", true)).toEqual(both);
    expect(toggleSort(both, "a", true)).toEqual([{ key: "b", descending: false }]);
    expect(toggleSort(both, "a", false)).toEqual([{ key: "a", descending: false }]);
    expect(toggleSort(both, "c", false)).toEqual([{ key: "c", descending: false }]);
  });
});

describe("filters", () => {
  const dependencies = { actor: ["group"], score: ["actor"] };
  const apply = (filters: Filters) => applyFilters(columns, rows, filters, dependencies);

  test("choices are limited by the filters that a column depends on", () => {
    const result = apply({ group: { type: "values", selected: [0] } });
    expect(result.rows).toEqual([0, 1]);
    expect(result.choices["actor"]!.values).toEqual([1, 2]);
    expect(result.choices["group"]!.values).toEqual([0, 1, 2]);
  });
  test("ranges include both limits, and a range over everything is not active", () => {
    expect(apply({ start: { type: "range", lower: 30, upper: 90 } }).rows).toEqual([1, 2, 3]);
    expect(apply({ start: { type: "range", lower: 30, upper: null } }).rows).toHaveLength(5);
    expect(apply({ start: { type: "range", lower: 0, upper: 150 } }).active.size).toBe(0);
  });
  test("a range hides rows without a value, whatever the other rows contain", () => {
    const score = { ...data[4]!, values: [0.5, NaN, 0.25, 0.75, 0.75, 0.75] };
    const columns = buildColumns([score], "frames", []);
    const range = (lower: number | null, upper: number | null) =>
      applyFilters(columns, rows, { score: { type: "range", lower, upper } }, {});
    expect(range(null, 0.6).rows).toEqual([0, 2]);
    expect(range(null, 0.8).rows).toEqual([0, 2, 3, 4, 5]);
    expect(range(0.2, 0.8).active).toEqual(new Set(["score"]));
    expect(range(null, null).rows).toEqual(rows);
    const empty = buildColumns([{ ...score, values: rows.map(() => NaN) }], "frames", []);
    const quantiles = { type: "quantiles", lower: 0, upper: 0.5 } as const;
    expect(applyFilters(empty, rows, { score: quantiles }, {}).rows).toEqual([]);
  });
  test("a column can have the name of a method of objects", () => {
    const named = buildColumns([{ ...data[4]!, key: "constructor" }], "frames", []);
    expect(applyFilters(named, rows, {}, {}).rows).toEqual(rows);
    expect([...allDependencies({}, "constructor")]).toEqual([]);
  });
  test("quantiles refer to the rows that the dependencies keep", () => {
    const filter = { type: "quantiles", lower: 0.5, upper: 1 } as const;
    expect(apply({ score: filter }).rows).toEqual([3, 4, 5]);
    expect(apply({ actor: { type: "values", selected: [1] }, score: filter }).rows).toEqual([2, 4]);
    expect(quantile([1, 2, 4], 0.75)).toBe(3);
  });
  test("selected labels are found again in other categories", () => {
    expect(relabel([0, 2], ["a", "b", "c"], ["b", "c", "d"])).toEqual([1]);
    expect(relabel([0, 2], ["a", "b", "c"], ["c", "a"])).toEqual([1, 0]);
  });
  test("a selected value keeps filtering if the other filters exclude it", () => {
    const actor: Filter = { type: "values", selected: [3] };
    const group: Filter = { type: "values", selected: [0] };
    const result = apply({ actor, group });
    expect(result.rows).toEqual([]);
    expect(result.choices["actor"]!.values).toEqual([1, 2]);
    expect(result.active).toEqual(new Set(["actor", "group"]));
  });
  test("choices only depend on the filters of the given columns", () => {
    // The actor depends on the group, but the score does not.
    const group: Filter = { type: "values", selected: [0] };
    const actor: Filter = { type: "values", selected: [1] };
    const { rows: kept, choices } = apply({ group, actor });
    expect(kept).toEqual([0]);
    expect([choices["score"]!.min, choices["score"]!.max]).toEqual([0.1, 0.5]);
  });
  test("circular dependencies end", () => {
    const circle = { actor: ["group"], group: ["actor"] };
    expect([...allDependencies(circle, "actor")].sort()).toEqual(["actor", "group"]);
    const filters: Filters = { group: { type: "values", selected: [0] } };
    expect(applyFilters(columns, rows, filters, circle).rows).toEqual([0, 1]);
  });
});

describe("settings", () => {
  test("stored settings are completed with the defaults", () => {
    const settings = readSettings({ render: { roiPadding: 7 } });
    expect(settings.render).toEqual({ ...defaultSettings().render, roiPadding: 7 });
  });
  test("a time unit that does not exist is replaced", () => {
    expect(readSettings({ table: { timeUnit: "minutes" } }).table.timeUnit).toBe("frames");
  });
  test("only existing keypoints are drawn", () => {
    const { render } = readSettings({ render: { keypoints: [0, 2, 9] } });
    expect(drawnKeypoints(render, 3)).toEqual({ keypoints: [0, 2], segments: [[0, 2]] });
  });
});

describe("overlay", () => {
  // Two individuals, two frames, one keypoint.
  const tracks = {
    data: new Float32Array([10, 20, NaN, NaN, 30, 40, 5, 90]),
    first: 7,
    frames: 2,
    individuals: 2,
    keypoints: 1,
  };
  test("the region contains all tracked keypoints and stays inside the video", () => {
    expect(boundingRegion(tracks, [0])).toEqual({ x: 10, y: 20, width: 20, height: 20 });
    const region = boundingRegion(tracks, [0, 1])!;
    expect(region).toEqual({ x: 5, y: 20, width: 25, height: 70 });
    const padded = padRegion(region, 10, { width: 36, height: 200 });
    expect(padded).toEqual({ x: 0, y: 10, width: 36, height: 90 });
  });
  test("labels are active at their first and last frame", () => {
    const label = { category: "chase", start: 3, stop: 5, highlighted: false };
    expect([2, 3, 5, 6].map((frame) => activeLabels([label], frame).length)).toEqual([0, 1, 1, 0]);
  });
  test("spans with the same labels divide the whole range", () => {
    const label = (start: number, stop: number) => ({
      ...{ category: "chase", start, stop, highlighted: true },
    });
    const spans = labelSpans([label(0, 4), label(4, 6), label(20, 30)], 2, 9);
    expect(spans.map(({ first, last, labels }) => [first, last, labels.length])).toEqual([
      [2, 3, 1],
      [4, 4, 2],
      [5, 6, 1],
      [7, 9, 0],
    ]);
  });
  test("a clip has an even size and the colors of the drawing order", () => {
    expect(clipSize({ x: 0, y: 0, width: 101, height: 333 }, 720)).toEqual({
      width: 218,
      height: 720,
    });
    expect(clipSize({ x: 0, y: 0, width: 400, height: 100 }, 720)).toEqual({
      width: 1280,
      height: 320,
    });
    expect(clipSize({ x: 0, y: 0, width: 1000, height: 300 }, "original")).toEqual({
      width: 1000,
      height: 300,
    });
    const { render } = defaultSettings();
    const chase = { category: "chase", start: 8, stop: 9, highlighted: true };
    const scene = { tracks, actor: 0, recipient: 1, labels: [chase] };
    const overlay = clipOverlay(scene, render, "xy", [7, 8], 2, () => "image");
    expect(overlay.spans).toEqual([
      {
        ...{ first: 7, last: 7, labels: null },
        colors: [
          [1, render.recipientColor],
          [0, render.actorColor],
        ],
      },
      {
        ...{ first: 8, last: 8, labels: "image" },
        colors: [
          [1, render.highlightRecipient ? render.highlightColor : render.recipientColor],
          [0, render.highlightActor ? render.highlightColor : render.actorColor],
        ],
      },
    ]);
  });
  test("lighter colors keep their hue", () => {
    expect(lighten("#800000", 1.5, 0.5)).toBe("rgba(192, 0, 0, 0.5)");
    expect(lighten("#FFFFFF", 1.5, 1)).toBe("rgba(255, 255, 255, 1)");
    expect(lighten("#404040", 1.5, 1)).toBe("rgba(96, 96, 96, 1)");
  });
});

describe("search", () => {
  const find = (search: string) =>
    findMatches(["follow slowly", "chase_far", "a chase", "Chase"], search, (text) => text);
  test("only texts that contain the search are found, the closest first", () => {
    expect(find("chase")).toEqual(["Chase", "chase_far", "a chase"]);
    expect(find("sow")).toEqual([]);
    expect(find(" ")).toHaveLength(4);
  });
});

describe("color", () => {
  test("colors survive the conversion", () => {
    for (const hex of ["#FF6965", "#66D3FF", "#000000", "#FFFFFF", "#123456", "#ABCDEF"]) {
      expect(hsvToHex(hexToHsv(hex))).toBe(hex);
    }
    expect(hexToHsv("#00FF00")).toEqual({ hue: 120, saturation: 1, value: 1 });
  });
});

test("steps are close to a hundredth of a range", () => {
  expect([rangeStep(0, 1), rangeStep(0.2, 0.8), rangeStep(0, 300), rangeStep(1, 1)]).toEqual([
    0.01, 0.01, 1, 1,
  ]);
});

test("only rows that are completely visible are counted", () => {
  expect([40 + 2 * 45, 40 + 3 * 45 - 1, 40 + 3 * 45, 10].map(fittingRows)).toEqual([2, 2, 3, 1]);
});
