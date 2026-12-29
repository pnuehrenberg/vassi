/** The video of one observation with its tracks and labels. The observation can change. */

import { untrack } from "svelte";
import { errorText } from "./app.svelte.ts";
import type { App } from "./app.svelte.ts";
import type { Region } from "./api.ts";
import { clipOverlay, clipSize, labelImage, writeClip } from "./clips.ts";
import { boundingRegion, drawOverlay, padRegion } from "./overlay.ts";
import type { Label, Scene, TrackWindow } from "./overlay.ts";
import {
  ClockSource,
  Player,
  UnsupportedVideo,
  VideoSource,
  hasExactFrames,
} from "./player.svelte.ts";
import type { Shown, Source } from "./player.svelte.ts";
import { IDENTITY } from "./table.ts";

const HEIGHT_WITHOUT_VIDEO = 1080;
const WRONG_BROWSER =
  "This browser does not tell which frame it shows. Use Chrome, Edge or another browser with the " +
  "same engine, or choose a color as the background in the render settings.";

export class Viewer {
  video = $state.raw<HTMLVideoElement>();
  stage = $state.raw<HTMLElement>();
  picture = $state.raw<HTMLCanvasElement>();
  overlay = $state.raw<HTMLCanvasElement>();

  player = $state.raw<Player | null>(null);
  /** What the user waits for, and which part of it is done. */
  status = $state<string | null>(null);
  progress = $state<number | null>(null);
  problem = $state<string | null>(null);
  /** Progress of the clip to download. */
  download = $state<number | null>(null);
  looped = $state(false);
  speed = $state(1);

  private tracks = $state.raw<TrackWindow | null>(null);
  /** Size of the stage in pixels of the screen, and its width in pixels of the page. */
  private size = $state.raw({ width: 0, height: 0, pageWidth: 1 });
  /** The server has converted the video that is shown. */
  private converted = false;
  private attempts = $state(0);
  /** State of the player before it was opened again. */
  private previous: { row: number; frame: number; playing: boolean } | null = null;
  private downloading: AbortController | null = null;

  private readonly row = $derived.by(() => this.opened());
  /** Row that the tracks belong to. The region follows it, and only changes once per observation. */
  private tracksRow = $state(0);
  readonly settings = $derived.by(() => this.app.settings.render);
  readonly group = $derived.by(() => this.app.group(this.text("group")));
  readonly category = $derived.by(() => this.text("category"));
  readonly start = $derived.by(() => Number(this.value("start")));
  readonly stop = $derived.by(() => Number(this.value("stop")));
  readonly rate = $derived.by(() => this.group?.video?.rate ?? this.settings.frameRate);
  readonly pair = $derived.by(() => ["actor", "recipient"].map(this.text).filter(Boolean));
  /** Column with the coordinates that are drawn. */
  readonly column = $derived.by(() => {
    const columns = Object.keys(this.app.state?.keypoints ?? {});
    const chosen = this.settings.keypointColumn;
    return chosen !== null && columns.includes(chosen) ? chosen : (columns[0] ?? null);
  });
  private readonly withVideo = $derived.by(
    () => this.settings.background === "video" && this.group?.video != null,
  );
  private readonly scene: Scene = $derived.by(() => ({
    tracks: this.tracks,
    actor: this.individual("actor"),
    recipient: this.individual("recipient"),
    labels: this.labels,
  }));

  readonly labels: Label[] = $derived.by(() => {
    const { settings, app, row } = this;
    const sameDyad = (other: number) =>
      IDENTITY.every((key) => app.value(key, other) === this.value(key));
    const shown = (other: number) => sameDyad(other) && (other === row || !app.deleted.has(other));
    const rows = settings.observations === "selected" ? [row] : app.rows.filter(shown);
    return rows.map((other) => ({
      category: `${app.value("category", other)}`,
      start: Number(app.value("start", other)),
      stop: Number(app.value("stop", other)),
      highlighted:
        settings.highlighted === "selected"
          ? other === row
          : app.value("category", other) === this.value("category"),
    }));
  });

  readonly region: Region = $derived.by(() => {
    const { tracks, settings } = this;
    const video = this.group?.video ?? null;
    const full = video && { x: 0, y: 0, width: video.width, height: video.height };
    if (tracks && (settings.cropRoi || !full)) {
      const everyone = Array.from({ length: tracks.individuals }, (_, index) => index);
      const pair = [this.scene.actor, this.scene.recipient].filter((index) => index >= 0);
      const bounds = boundingRegion(tracks, settings.cropRoi ? pair : everyone);
      if (bounds) return padRegion(bounds, settings.roiPadding, video);
    }
    return full ?? { x: 0, y: 0, width: 16, height: 9 };
  });

  /** Has to be called while a component is initialized. */
  constructor(
    private readonly app: App,
    private readonly opened: () => number,
  ) {
    this.tracksRow = untrack(opened);
    $effect(() => this.openAgain());
    $effect(() => {
      void this.settings.convertedHeight;
      if (this.converted) this.attempts = untrack(() => this.attempts) + 1;
    });
    $effect(() => this.observeSize());
    $effect(() => this.paintAgain());
    $effect(() => () => this.downloading?.abort());
  }

  private value = (key: string) => this.app.value(key, this.row);
  private text = (key: string) => `${this.value(key) ?? ""}`;
  private individual(key: string): number {
    const id = this.app.value(key, this.tracksRow);
    return this.group?.individuals.map(String).indexOf(`${id}`) ?? -1;
  }

  setLooped(looped: boolean) {
    this.looped = looped;
    if (this.player) this.player.looped = looped;
  }

  setSpeed(speed: number) {
    this.speed = speed;
    this.player?.setSpeed(speed);
  }

  /** Open the player, and do it again after changes that need other data. */
  private openAgain() {
    const { video, settings, withVideo, column, group, rate, row } = this;
    const { intervalPadding, convertAlways } = settings;
    // A change of one of these opens the player again. An edit of the observation does not.
    void [withVideo, column, group, convertAlways, this.attempts];
    if (!video) return;
    const controller = new AbortController();
    const { signal } = controller;
    this.status = "Loading";
    this.problem = null;
    const margin = Math.round(intervalPadding * rate);
    untrack(() => this.open(video, margin, signal)).catch((error: unknown) => {
      if (!signal.aborted) this.fail(error);
    });
    return () => {
      controller.abort();
      const { player } = this;
      if (player?.ready) this.previous = { row, frame: player.position, playing: player.playing };
      player?.close();
      this.player = null;
    };
  }

  private async open(video: HTMLVideoElement, margin: number, signal: AbortSignal) {
    const { group, rate, row } = this;
    if (this.withVideo && !hasExactFrames()) throw new Error(WRONG_BROWSER);
    if (!group) throw new Error(`The tracks do not contain the group ${this.text("group")}.`);
    const parts = this.withVideo ? await this.app.videoParts(group) : [];
    const count = parts.reduce((sum, { times }) => sum + times.length, 0);
    const end = count > 0 ? count - 1 : Math.max(group.last ?? this.stop, this.stop);
    const interval = `The interval from ${this.start} to ${this.stop}`;
    if (this.stop < 0)
      throw new Error(`${interval} has negative timestamps, which cannot be shown.`);
    if (this.start > end)
      throw new Error(`${interval} is outside of the video, whose frames are 0 to ${end}.`);
    const first = Math.max(0, Math.min(this.start - margin, end));
    const last = Math.min(end, this.stop + margin);
    const tracks = await this.loadTracks(first, last);
    if (signal.aborted) return;
    this.tracks = tracks;
    this.tracksRow = row;

    let source: Source;
    const part = parts.find((file) => file.first <= first && last < file.first + file.times.length);
    if (!this.withVideo) {
      this.converted = false;
      source = new ClockSource(rate);
    } else {
      const original =
        part && !this.settings.convertAlways && !this.app.unsupported.has(part.id)
          ? await this.openOriginal(video, part.id, part.times, part.first)
          : null;
      if (signal.aborted) return original?.close();
      this.converted = original === null;
      source = original ?? (await this.openConverted(video, first, last, signal));
    }
    if (signal.aborted) return source.close();

    source.onerror = (error) => {
      if (error instanceof UnsupportedVideo && part && !this.converted) {
        this.app.unsupported.add(part.id);
        this.attempts += 1;
      } else this.fail(error);
    };
    const { previous } = this;
    this.previous = null;
    const frame = previous?.row === row ? previous.frame : undefined;
    const player = new Player(first, last, source, (shown) => this.paint(shown), frame);
    player.setSpeed(this.speed);
    player.looped = this.looped;
    this.player = player;
    this.status = this.progress = null;
    if (previous?.playing) player.play();
  }

  /** Open a file of the user. The result is `null` if the browser cannot play it. */
  private async openOriginal(
    video: HTMLVideoElement,
    id: string,
    times: Float64Array,
    offset: number,
  ): Promise<Source | null> {
    const { api, unsupported } = this.app;
    try {
      return await VideoSource.open(video, api.videoFile(id), times, offset);
    } catch (error) {
      if (!(error instanceof UnsupportedVideo)) throw error;
      // This raises the error of the server if the file could not be sent.
      await api.checkVideo(id);
      unsupported.add(id);
      return null;
    }
  }

  private async openConverted(
    video: HTMLVideoElement,
    first: number,
    last: number,
    signal: AbortSignal,
  ): Promise<Source> {
    const { app, group } = this;
    if (!group?.video) throw new Error("this group does not have a video");
    if (app.readOnly) throw new Error("this browser cannot play the video");
    const { width, height, rate } = group.video;
    const region = { x: 0, y: 0, width, height };
    const { convertedHeight } = this.settings;
    const limit = convertedHeight === "original" ? height : Math.min(height, convertedHeight);
    this.status = "Converting the video";
    const clip = await writeClip(
      app.api,
      {
        group: `${group.id}`,
        first,
        last,
        purpose: "playback",
        region,
        ...clipSize(region, limit),
        rate,
        background: null,
        overlay: null,
      },
      signal,
      (fraction) => (this.progress = fraction),
    );
    const times = await app.api.clipTimes(clip.id);
    signal.throwIfAborted();
    return VideoSource.open(video, app.api.clipFile(clip.id), times, first);
  }

  /** The tracks from `first` to `last`, or the part of this range that is tracked. */
  private async loadTracks(first: number, last: number): Promise<TrackWindow | null> {
    const { group, column, app } = this;
    const file = group?.tracks[column ?? ""];
    if (!group || column === null || file === undefined) return null;
    const start = Math.max(first, group.first!);
    const frames = Math.min(last, group.last!) - start + 1;
    if (frames <= 0) return null;
    const individuals = group.individuals.length;
    const keypoints = app.state!.keypoints[column]!;
    const step = individuals * keypoints * 2 * Float32Array.BYTES_PER_ELEMENT;
    const from = (start - group.first!) * step;
    const data = await app.api.tracks(file, from, from + frames * step);
    return { data, first: start, frames, individuals, keypoints };
  }

  private fail(error: unknown) {
    if (this.player) this.player.pause();
    else {
      // They still show the previous observation.
      for (const canvas of [this.picture, this.overlay]) {
        canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
      }
    }
    this.status = this.progress = null;
    this.problem = errorText(error);
  }

  private observeSize() {
    const { stage } = this;
    if (!stage) return;
    const observer = new ResizeObserver(([entry]) => {
      if (!entry) return;
      const { width, height } = entry.contentRect;
      const [box] = entry.devicePixelContentBoxSize ?? [];
      this.size = {
        width: box?.inlineSize ?? Math.round(width * devicePixelRatio),
        height: box?.blockSize ?? Math.round(height * devicePixelRatio),
        pageWidth: stage.clientWidth || 1,
      };
    });
    try {
      observer.observe(stage, { box: "device-pixel-content-box" });
    } catch {
      // Safari does not know this box.
      observer.observe(stage);
    }
    return () => observer.disconnect();
  }

  /** Setting the size of a canvas clears it, so the frame is drawn again right after it. */
  private paintAgain() {
    const { picture, overlay, size, player } = this;
    if (!picture || !overlay) return;
    for (const canvas of [picture, overlay]) {
      if (canvas.width !== size.width) canvas.width = size.width;
      if (canvas.height !== size.height) canvas.height = size.height;
    }
    void [$state.snapshot(this.settings), this.region, this.scene];
    if (player?.shown) this.paint(player.shown);
  }

  /** Draw the picture and the overlay of the same frame in one step. */
  private paint({ frame, image }: Shown) {
    const picture = this.picture?.getContext("2d");
    const overlay = this.overlay?.getContext("2d");
    const { region, size, settings, group } = this;
    if (!picture || !overlay || size.width === 0) return;
    if (image) {
      const scaleX = image.displayWidth / (group?.video?.width ?? image.displayWidth);
      const scaleY = image.displayHeight / (group?.video?.height ?? image.displayHeight);
      picture.drawImage(
        image,
        ...[region.x * scaleX, region.y * scaleY, region.width * scaleX, region.height * scaleY],
        ...([0, 0, size.width, size.height] as const),
      );
    } else {
      picture.fillStyle = settings.backgroundColor;
      picture.fillRect(0, 0, size.width, size.height);
    }
    drawOverlay(overlay, this.scene, settings, region, frame, size.width / size.pageWidth);
  }

  /** Save the shown interval with its overlay as a video file. */
  async save() {
    const { player, app, group, settings, region, scene } = this;
    if (!player) return;
    const controller = (this.downloading = new AbortController());
    const { convertedHeight } = settings;
    // Without a video, the unit of the tracks can be anything.
    const free = convertedHeight === "original" && !group?.video;
    const size = clipSize(region, free ? HEIGHT_WITHOUT_VIDEO : convertedHeight);
    // Lines and labels have the same share of the picture as on the page.
    const pixelRatio = size.width / this.size.pageWidth;
    const range: [number, number] = [player.first, player.last];
    const parts = [`${group?.id ?? "video"}`.split("/").at(-1), this.category, this.start];
    this.download = 0;
    this.problem = null;
    try {
      const clip = await writeClip(
        app.api,
        {
          group: this.text("group"),
          first: range[0],
          last: range[1],
          purpose: "download",
          region,
          ...size,
          rate: this.rate,
          background: this.withVideo ? null : settings.backgroundColor,
          overlay: clipOverlay(scene, settings, this.column ?? "", range, pixelRatio, (labels) =>
            labelImage(labels, settings, size, pixelRatio),
          ),
        },
        controller.signal,
        (fraction) => (this.download = fraction),
      );
      const link = document.createElement("a");
      link.href = app.api.clipFile(clip.id, `${parts.join("_").replace(/[^\w.-]+/g, "-")}.mp4`);
      link.download = "";
      link.click();
    } catch (error) {
      if (!controller.signal.aborted) this.problem = errorText(error);
    } finally {
      this.download = null;
    }
  }

  cancelDownload() {
    this.downloading?.abort();
  }
}
