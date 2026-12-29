/** Conversion between hexadecimal colors and hue, saturation and value. */

export interface Hsv {
  /** Degrees. */
  hue: number;
  /** From 0 to 1, like `value`. */
  saturation: number;
  value: number;
}

export const isHex = (text: string): boolean => /^#[\da-f]{6}$/i.test(text);

export function hexToHsv(hex: string): Hsv {
  const [red, green, blue] = [1, 3, 5].map((start) =>
    parseInt(hex.slice(start, start + 2), 16),
  ) as [number, number, number];
  const value = Math.max(red, green, blue);
  const range = value - Math.min(red, green, blue);
  let hue = 0;
  if (range > 0) {
    if (value === red) hue = (green - blue) / range;
    else if (value === green) hue = (blue - red) / range + 2;
    else hue = (red - green) / range + 4;
  }
  return {
    hue: (hue * 60 + 360) % 360,
    saturation: value === 0 ? 0 : range / value,
    value: value / 255,
  };
}

export function hsvToHex({ hue, saturation, value }: Hsv): string {
  const channel = (offset: number) => {
    const position = (offset + hue / 60) % 6;
    const share = Math.max(0, Math.min(position, 4 - position, 1));
    const level = Math.round(255 * value * (1 - saturation * share));
    return level.toString(16).padStart(2, "0");
  };
  return `#${channel(5)}${channel(3)}${channel(1)}`.toUpperCase();
}
