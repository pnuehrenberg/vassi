/** Times as hh:mm:ss.mmm. */

import type { Edited, Input, Notation, Part } from "./numbers.ts";

/** Number of units that a time needs: only seconds, also minutes, or also hours. */
export const unitsOf = (seconds: number): number => (seconds >= 3600 ? 3 : seconds >= 60 ? 2 : 1);

/** Text of a time with at least the given number of units. */
export function formatTime(seconds: number, units: number): string {
  const total = Math.max(0, Math.round(1000 * seconds));
  const milliseconds = `${total % 1000}`.padStart(3, "0");
  const parts = [total / 3_600_000, (total / 60_000) % 60, (total / 1000) % 60];
  const shown = parts.slice(-Math.max(units, unitsOf(total / 1000)));
  return `${shown.map((part) => `${Math.floor(part)}`.padStart(2, "0")).join(":")}.${milliseconds}`;
}

/** Seconds of a text such as 1:23.4 or 83.4, or `NaN`. */
export function parseTime(text: string): number {
  if (!/^(\d+:([0-5]?\d:)?[0-5]?\d(\.\d*)?|\d+\.?\d*|\.\d+)$/.test(text.trim())) return NaN;
  return text.split(":").reduce((sum, part) => 60 * sum + Number(part), 0);
}

const isDigit = (character = "") => /^\d$/.test(character);
const replaceAt = (text: string, at: number, part: string) =>
  text.slice(0, at) + part + text.slice(at + part.length);

function typeDigit({ text, caret }: Edited, digit: string): Edited {
  const at = isDigit(text[caret]) ? caret : caret + 1;
  if (at >= text.length) return { text, caret };
  // Minutes and seconds end at 59. A larger digit is the second one.
  const isTens = /^\d\d(:\d\d)?\.\d+$/.test(text.slice(at));
  const part = isTens && digit > "5" ? `0${digit}` : digit;
  return { text: replaceAt(text, at, part), caret: at + part.length };
}

/** Finish a part of the time. A single digit before the separator is its second digit. */
function typeSeparator({ text, caret }: Edited, separator: string): Edited {
  const single = /^\d\d\D/.test(text.slice(Math.max(0, caret - 1))) && isDigit(text[caret - 1]);
  const end = single ? caret + 1 : caret;
  if (end === 0 || end >= text.length || isDigit(text[end])) return { text, caret };
  const padded = single ? replaceAt(text, caret - 1, `0${text[caret - 1]}`) : text;
  // A colon after the last part tells that this part has a larger unit.
  const grows = separator === ":" && text[end] === "." && countUnits(text) < 3;
  return {
    text: grows ? `${padded.slice(0, end)}:00${padded.slice(end)}` : padded,
    caret: end + 1,
  };
}

/**
 * Edit a time without changing its form. Typed digits replace those after the cursor, and deleted
 * ones become zero. The result is a valid time after every key.
 */
export function overtype(text: string, start: number, end: number, input: Input): Edited {
  if (text === "") return overtype(formatTime(0, 1), 0, 0, input);
  if (typeof input === "string" && input.length > 1) {
    const seconds = parseTime(input);
    if (Number.isNaN(seconds)) return { text, caret: end };
    const pasted = formatTime(seconds, countUnits(text));
    return { text: pasted, caret: pasted.length };
  }
  const cleared = replaceAt(text, start, text.slice(start, end).replace(/\d/g, "0"));
  if (typeof input === "string") {
    const edited = { text: cleared, caret: start };
    if (isDigit(input)) return typeDigit(edited, input);
    return /[:.,]/.test(input) ? typeSeparator(edited, input) : { text, caret: end };
  }
  if (start < end) return { text: cleared, caret: start };
  const { forward } = input;
  const next = forward ? start : start - 1;
  const at = isDigit(text[next]) ? next : next + (forward ? 1 : -1);
  if (!isDigit(text[at])) return { text, caret: start };
  return { text: replaceAt(text, at, "0"), caret: forward ? at + 1 : at };
}

/** Number of hours, minutes and seconds in a text. */
const countUnits = (text: string) => text.split(":").length;

/**
 * The hours, minutes, seconds and milliseconds of a text, which change in steps of `size`. The size
 * of the milliseconds is `smallest`.
 */
export function timeParts(text: string, smallest: number): Part[] {
  const sizes = [3600, 60, 1, smallest].slice(-1 - countUnits(text));
  return [...text.matchAll(/\d+/g)].map(({ 0: digits, index }, position) => ({
    start: index,
    end: index + digits.length,
    size: sizes[position]!,
  }));
}

export const timeNotation = (units: number, smallest: number): Notation => ({
  overtype,
  parts: (text) => timeParts(text, smallest),
  parse: parseTime,
  format: (seconds, like = "") => formatTime(seconds, Math.max(units, countUnits(like))),
});
