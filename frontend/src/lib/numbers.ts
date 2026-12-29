/** Input of numbers. */

/** A text with the position of the cursor. */
export interface Edited {
  text: string;
  caret: number;
}

/** Digits of a text that count something larger or smaller than the others, such as minutes. */
export interface Part {
  start: number;
  end: number;
  /** The number for one step of this part. */
  size: number;
}

/** Typed or pasted text, or the direction in which something is deleted. */
export type Input = string | { forward: boolean };

/** How an input writes and reads a number. */
export type Notation = {
  /** The number of a text, or `NaN`. */
  parse: (text: string) => number;
  /** The text of a number. `like` is another text, whose form can be kept. */
  format: (value: number, like?: string) => string;
} & (
  | {
      /** Whether a text can be typed on the way to a number. */
      isStart: (text: string) => boolean;
    }
  | {
      /** The text after an input in place of the selection, for texts with a fixed form. */
      overtype: (text: string, start: number, end: number, input: Input) => Edited;
      parts: (text: string) => Part[];
    }
);

/** Whether `text` can be typed on the way to a number. */
export const isNumberStart = (text: string, whole: boolean): boolean =>
  (whole ? /^-?\d*$/ : /^-?\d*\.?\d*(?:(?<=\d\.?)e-?\d*)?$/i).test(text);

export const plainNotation = (whole: boolean, decimals = 12): Notation => ({
  isStart: (text) => isNumberStart(text, whole),
  parse: (text) => (text.trim() === "" ? NaN : Number(text)),
  format: (value) => `${round(value, decimals)}`,
});

/** Handler for `beforeinput` that only lets through what the notation allows. */
export const onlyNumbers =
  (notation: Notation) => (event: InputEvent & { currentTarget: HTMLInputElement }) => {
    const { currentTarget: input, data, inputType } = event;
    const { value } = input;
    const [start, end] = [input.selectionStart ?? 0, input.selectionEnd ?? value.length];
    if ("isStart" in notation) {
      if (data === null) return;
      if (!notation.isStart(value.slice(0, start) + data + value.slice(end)))
        event.preventDefault();
      return;
    }
    // Others are not edits, such as the line break that submits a form.
    if (data === null && !inputType.startsWith("delete")) return;
    event.preventDefault();
    const change = data ?? { forward: inputType.endsWith("Forward") };
    const { text, caret } = notation.overtype(value, start, end, change);
    input.value = text;
    input.setSelectionRange(caret, caret);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  };

/** Rounded, which also removes the small errors of adding decimal fractions. */
export const round = (value: number, decimals: number): number => Number(value.toFixed(decimals));

/** Power of ten that is close to a hundredth of a range. */
export const rangeStep = (min: number, max: number): number =>
  max > min ? 10 ** Math.round(Math.log10((max - min) / 100)) : 1;
