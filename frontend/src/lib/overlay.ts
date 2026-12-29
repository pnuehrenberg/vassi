/** Drawing of tracks and labels for one frame. */

import { entryOf } from "./records.ts";
import type { Region } from "./api.ts";
import type { RenderSettings } from "./settings.ts";
import { drawnKeypoints } from "./settings.ts";

/** Keypoints from `first` on, as frames x individuals x keypoints x (x, y), `NaN` if missing. */
export interface TrackWindow {
  data: Float32Array;
  first: number;
  frames: number;
  individuals: number;
  keypoints: number;
}

export interface Label {
  category: string;
  start: number;
  stop: number;
  highlighted: boolean;
}

export interface Scene {
  tracks: TrackWindow | null;
  /** Position of the actor and the recipient among the individuals, -1 if there is none. */
  actor: number;
  recipient: number;
  labels: Label[];
}

const offsetOf = (tracks: TrackWindow, individual: number, frame: number) =>
  ((frame - tracks.first) * tracks.individuals + individual) * tracks.keypoints * 2;

const inWindow = (tracks: TrackWindow, frame: number) =>
  frame >= tracks.first && frame < tracks.first + tracks.frames;

/** Smallest region that contains the given individuals at all times, or `null` without tracks. */
export function boundingRegion(tracks: TrackWindow, individuals: number[]): Region | null {
  let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
  for (let frame = tracks.first; inWindow(tracks, frame); frame++) {
    for (const individual of individuals) {
      const start = offsetOf(tracks, individual, frame);
      for (let index = start; index < start + tracks.keypoints * 2; index += 2) {
        const x = tracks.data[index]!;
        const y = tracks.data[index + 1]!;
        if (Number.isNaN(x) || Number.isNaN(y)) continue;
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
    }
  }
  if (left > right) return null;
  return { x: left, y: top, width: right - left, height: bottom - top };
}

/**
 * Add a margin to a region and cut it at the borders of the video. The borders have even
 * coordinates, because most videos store one color for two pixels.
 */
export function padRegion(
  region: Region,
  padding: number,
  video: { width: number; height: number } | null,
): Region {
  const limit = video ?? { width: Infinity, height: Infinity };
  const low = video ? 0 : -Infinity;
  const left = Math.max(low, 2 * Math.floor((region.x - padding) / 2));
  const top = Math.max(low, 2 * Math.floor((region.y - padding) / 2));
  const right = Math.min(limit.width, 2 * Math.ceil((region.x + region.width + padding) / 2));
  const bottom = Math.min(limit.height, 2 * Math.ceil((region.y + region.height + padding) / 2));
  if (right <= left || bottom <= top) return { x: 0, y: 0, width: 1, height: 1, ...video };
  return { x: left, y: top, width: right - left, height: bottom - top };
}

/** A color with its lightness multiplied by `factor`, as an rgba string. */
export function lighten(hex: string, factor: number, alpha: number): string {
  const channels = [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16) / 255);
  const max = Math.max(...channels);
  const min = Math.min(...channels);
  const lightness = (max + min) / 2;
  const target = Math.min(1, lightness * factor);
  // Keeping hue and saturation scales the distance of each channel from the lightness.
  const spread = (value: number) => 1 - Math.abs(2 * value - 1);
  const scale = spread(lightness) === 0 ? 0 : spread(target) / spread(lightness);
  const [r, g, b] = channels.map((value) =>
    Math.round(255 * Math.min(1, Math.max(0, target + (value - lightness) * scale))),
  );
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Color of the highlighted observations of a category. */
export const highlightColor = (category: string, settings: RenderSettings) =>
  entryOf(settings.categoryColors, category) ?? settings.highlightColor;

const isHighlighted = (label: Label, settings: RenderSettings) =>
  settings.highlight && label.highlighted;

/** Labels of the observations that contain a frame, both ends included. */
export const activeLabels = (labels: Label[], frame: number) =>
  labels.filter(({ start, stop }) => start <= frame && frame <= stop);

/** Frames in which the same labels are shown. */
export interface LabelSpan {
  first: number;
  last: number;
  labels: Label[];
}

/** Divide the frames from `first` to `last` where a label starts or stops. */
export function labelSpans(labels: Label[], first: number, last: number): LabelSpan[] {
  const starts = labels.flatMap(({ start, stop }) => [start, stop + 1]);
  const inside = starts.filter((frame) => frame > first && frame <= last);
  const sorted = [...new Set([first, ...inside])].sort((a, b) => a - b);
  return sorted.map((frame, index) => ({
    first: frame,
    last: (sorted[index + 1] ?? last + 1) - 1,
    labels: activeLabels(labels, frame),
  }));
}

/** Individuals with their colors in the order in which they are drawn. */
export function trackColors(
  { tracks, actor, recipient }: Scene,
  settings: RenderSettings,
  labels: Label[],
): [individual: number, color: string][] {
  if (!tracks || !settings.drawTrajectories) return [];
  const highlighted = labels.findLast((label) => isHighlighted(label, settings));
  const highlight = highlighted ? highlightColor(highlighted.category, settings) : null;
  const colors = Array.from({ length: tracks.individuals }, (_, index) => index)
    .filter((individual) => individual !== actor && individual !== recipient)
    .map((individual): [number, string] => [individual, settings.otherColor]);
  if (recipient >= 0) {
    const color = settings.highlightRecipient && highlight;
    colors.push([recipient, color || settings.recipientColor]);
  }
  if (actor >= 0) {
    const color = settings.highlightActor && highlight;
    colors.push([actor, color || settings.actorColor]);
  }
  return colors;
}

/** Width of the lines and radius of the points in pixels of the canvas. */
export function strokeSize(settings: RenderSettings, pixelRatio: number) {
  const size = settings.overlaySize * pixelRatio;
  return { lineWidth: size / 2, radius: size / 2 };
}

/**
 * Draw the overlay of a frame on a cleared canvas that shows `region`.
 * `pixelRatio` is the number of canvas pixels per pixel of the page.
 *
 * `OverlayPainter` in `_clips.py` draws the tracks of a clip in the same way.
 */
export function drawOverlay(
  context: CanvasRenderingContext2D,
  scene: Scene,
  settings: RenderSettings,
  region: Region,
  frame: number,
  pixelRatio: number,
): void {
  const { canvas } = context;
  context.clearRect(0, 0, canvas.width, canvas.height);
  const labels = activeLabels(scene.labels, frame);
  const { tracks } = scene;
  if (tracks && inWindow(tracks, frame)) {
    const { keypoints, segments } = drawnKeypoints(settings, tracks.keypoints);
    const { lineWidth, radius } = strokeSize(settings, pixelRatio);
    for (const [individual, color] of trackColors(scene, settings, labels)) {
      const offset = offsetOf(tracks, individual, frame);
      const points = Array.from({ length: tracks.keypoints }, (_, keypoint) => ({
        x: ((tracks.data[offset + keypoint * 2]! - region.x) * canvas.width) / region.width,
        y: ((tracks.data[offset + keypoint * 2 + 1]! - region.y) * canvas.height) / region.height,
      }));
      const known = (keypoint: number) =>
        !Number.isNaN(points[keypoint]!.x) && !Number.isNaN(points[keypoint]!.y);
      context.strokeStyle = context.fillStyle = color;
      context.lineWidth = lineWidth;
      context.beginPath();
      for (const [start, end] of segments) {
        if (!known(start) || !known(end)) continue;
        context.moveTo(points[start]!.x, points[start]!.y);
        context.lineTo(points[end]!.x, points[end]!.y);
      }
      context.stroke();
      for (const keypoint of keypoints.filter(known)) {
        context.beginPath();
        context.arc(points[keypoint]!.x, points[keypoint]!.y, radius, 0, 2 * Math.PI);
        context.fill();
      }
    }
  }
  if (settings.drawLabel) drawLabels(context, labels, settings, pixelRatio);
}

/** Draw the names of categories above each other at the bottom of the canvas. */
export function drawLabels(
  context: CanvasRenderingContext2D,
  labels: Label[],
  settings: RenderSettings,
  pixelRatio: number,
): void {
  const { width, height } = context.canvas;
  const size = Math.max(12 * pixelRatio, height * 0.046);
  const padding = size * 0.3;
  context.font = `${size}px Roboto, "Helvetica Neue", Arial, sans-serif`;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.lineWidth = size / 12;
  labels.forEach((label, position) => {
    const highlighted = isHighlighted(label, settings);
    const color = highlightColor(label.category, settings);
    const boxWidth = context.measureText(label.category).width + 2 * padding;
    const boxHeight = size + 2 * padding;
    const y = height * 0.9 - position * (boxHeight + padding);
    context.beginPath();
    context.roundRect((width - boxWidth) / 2, y - boxHeight / 2, boxWidth, boxHeight, padding);
    context.fillStyle = lighten(highlighted ? color : settings.boxColor, 1.5, 0.5);
    context.fill();
    if (highlighted) {
      context.strokeStyle = color;
      context.stroke();
    }
    context.fillStyle = highlighted ? color : settings.textColor;
    context.fillText(label.category, width / 2, y);
  });
}
