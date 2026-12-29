/** Short videos that the server writes: converted intervals, and downloads with the overlay. */

import type { Api, ClipOverlay, ClipRequest, ClipState, Region } from "./api.ts";
import { drawLabels, labelSpans, strokeSize, trackColors } from "./overlay.ts";
import type { Label, Scene } from "./overlay.ts";
import { drawnKeypoints } from "./settings.ts";
import type { RenderSettings } from "./settings.ts";

const WIDEST_RATIO = 16 / 9;
const POLL_INTERVAL = 100;

/** Size of a clip of a region. With a height, the region is fitted into a 16:9 picture. */
export function clipSize(
  region: Region,
  height: RenderSettings["convertedHeight"],
): { width: number; height: number } {
  const scale =
    height === "original"
      ? 1
      : Math.min(height / region.height, (height * WIDEST_RATIO) / region.width);
  const even = (length: number) => Math.max(2, 2 * Math.round((length * scale) / 2));
  return { width: even(region.width), height: even(region.height) };
}

/** The overlay as the server draws it. The labels are drawn here, as they need the same font. */
export function clipOverlay(
  scene: Scene,
  settings: RenderSettings,
  column: string,
  [first, last]: [number, number],
  pixelRatio: number,
  labelImage: (labels: Label[]) => string,
): ClipOverlay {
  const { lineWidth, radius } = strokeSize(settings, pixelRatio);
  return {
    column,
    ...drawnKeypoints(settings, scene.tracks?.keypoints ?? 0),
    line_width: lineWidth,
    radius,
    spans: labelSpans(scene.labels, first, last).map(({ labels, ...span }) => ({
      ...span,
      colors: trackColors(scene, settings, labels),
      labels: settings.drawLabel && labels.length > 0 ? labelImage(labels) : null,
    })),
  };
}

/** Transparent picture of the size of the clip with the labels, as Base64. */
export function labelImage(
  labels: Label[],
  settings: RenderSettings,
  { width, height }: { width: number; height: number },
  pixelRatio: number,
): string {
  const canvas = document.createElement("canvas");
  Object.assign(canvas, { width, height });
  const context = canvas.getContext("2d");
  if (!context) throw new Error("the browser cannot draw the labels");
  drawLabels(context, labels, settings, pixelRatio);
  return canvas.toDataURL("image/png").split(",")[1]!;
}

/** Let the server write a clip. If `signal` is aborted, the server stops. */
export async function writeClip(
  api: Api,
  request: ClipRequest,
  signal: AbortSignal,
  onprogress: (fraction: number) => void,
): Promise<ClipState> {
  let clip = await api.startClip(request);
  while (clip.state === "running") {
    onprogress(clip.done / clip.total);
    await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL));
    if (signal.aborted) {
      await api.cancelClip(clip.id);
      signal.throwIfAborted();
    }
    clip = await api.clip(clip.id);
  }
  if (clip.state === "failed") throw new Error(clip.error ?? "the clip could not be written");
  return clip;
}
