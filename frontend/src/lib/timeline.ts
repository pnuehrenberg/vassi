/** Relation between frames and times. `times` holds the start of each frame in seconds. */

/** Position of the entry of the sorted `times` that is closest to `time`. */
export function nearestFrame(times: ArrayLike<number>, time: number): number {
  let low = 0;
  let high = times.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if ((times[middle]! + times[middle + 1]!) / 2 < time) low = middle + 1;
    else high = middle;
  }
  return low;
}

/** A time at which a frame is shown for certain, halfway to the next frame. */
export function middleOfFrame(times: ArrayLike<number>, frame: number): number {
  const start = times[frame]!;
  const next = times[frame + 1];
  if (next !== undefined) return (start + next) / 2;
  const previous = times[frame - 1];
  return previous === undefined ? start : start + (start - previous) / 2;
}

export const clamp = (value: number, low: number, high: number) =>
  Math.min(Math.max(value, low), high);
