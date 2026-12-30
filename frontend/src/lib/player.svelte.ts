/**
 * Playback of a range of frames.
 *
 * A source reports each frame together with its number, and both are drawn at once. The number comes
 * from the timestamp of the image itself, so the overlay cannot belong to another frame.
 */

import { clamp, middleOfFrame, nearestFrame } from "./timeline.ts";

export interface Shown {
  frame: number;
  /** Image of the frame, or `null` for a plain background. */
  image: VideoFrame | null;
}

export interface Source {
  /** Called for every frame that the source shows. The receiver has to close the image. */
  onframe: (shown: Shown) => void;
  /** Called at the end of the file, which can come before its last frame was reported. */
  onend: () => void;
  /** The source does not deliver frames anymore, or not the right ones. */
  onerror: (error: Error) => void;
  /** Frames can still be from the time before the last seek. */
  readonly seeking: boolean;
  play(): void;
  pause(): void;
  seek(frame: number): void;
  setSpeed(speed: number): void;
  close(): void;
}

/**
 * Only browsers with the engine of Chrome tell the exact time of a frame. With the time from another
 * browser, the overlay would belong to another frame than the picture.
 */
export const hasExactFrames = () => /Chrome\/\d/.test(navigator.userAgent);

/** The browser cannot decode the video. */
export class UnsupportedVideo extends Error {}

/** An error during playback. A file can have parts that the browser cannot decode. */
function playbackError({ error }: HTMLVideoElement): Error {
  const message = error?.message || "the video stopped";
  return error?.code === MediaError.MEDIA_ERR_DECODE
    ? new UnsupportedVideo(message)
    : new Error(message);
}

/** Limit of the wait for a picture after the event of its seek, in milliseconds. */
const PICTURE_DELAY = 100;

export class VideoSource implements Source {
  onframe: (shown: Shown) => void = ({ image }) => image?.close();
  onend: () => void = () => undefined;
  onerror: (error: Error) => void = () => undefined;
  /** Frame of the seek whose event has not arrived. `video.seeking` ends before the event. */
  private requested: number | null = null;
  /** Frame to seek after that. */
  private waiting: number | null = null;
  /** Ends the wait for the picture of the last seek. */
  private timer: ReturnType<typeof setTimeout> | undefined;
  private callback = 0;

  private constructor(
    private readonly video: HTMLVideoElement,
    /** Time of each frame of the file. */
    private readonly times: Float64Array,
    /** Number of the first frame of the file. */
    private readonly offset: number,
  ) {
    video.onended = () => this.onend();
    video.onerror = () => this.onerror(playbackError(video));
    video.onseeked = () => this.finishSeek();
    this.listen();
  }

  static async open(
    video: HTMLVideoElement,
    url: string,
    times: Float64Array,
    offset: number,
  ): Promise<VideoSource> {
    await new Promise<void>((resolve, reject) => {
      const fail = () => reject(new UnsupportedVideo(video.error?.message || "no picture"));
      // Without a decoder for the picture, some browsers only play the sound.
      video.onloadedmetadata = () => (video.videoWidth > 0 ? resolve() : fail());
      video.onerror = fail;
      video.src = url;
    });
    return new VideoSource(video, times, offset);
  }

  private listen() {
    this.callback = this.video.requestVideoFrameCallback(() => {
      if (this.report() !== null) this.listen();
    });
  }

  /**
   * Pass on the current picture with the frame number that belongs to its timestamp. The result is
   * `null` after an error.
   */
  private report(): number | null {
    let image: VideoFrame;
    try {
      image = new VideoFrame(this.video);
    } catch (error) {
      this.onerror(error instanceof Error ? error : new Error(`${error}`));
      return null;
    }
    const frame = this.offset + nearestFrame(this.times, image.timestamp / 1e6);
    this.onframe({ frame, image });
    return frame;
  }

  private finishSeek() {
    const { requested, waiting } = this;
    this.requested = this.waiting = null;
    if (waiting !== null) {
      this.seek(waiting);
      return;
    }
    // A frame that arrives while no callback is registered is not reported otherwise.
    const shown = this.report();
    // The picture can come after the event.
    if (this.video.paused && shown !== null && requested !== null && shown !== requested) {
      this.timer = setTimeout(() => this.check(requested), PICTURE_DELAY);
    }
  }

  /** Some files tell the time of a frame in a way in which it cannot be reached. */
  private check(requested: number) {
    const shown = this.report();
    if (shown !== null && shown !== requested) {
      this.onerror(new UnsupportedVideo(`the browser does not show frame ${requested}`));
    }
  }

  get seeking() {
    return this.requested !== null;
  }

  play() {
    clearTimeout(this.timer);
    // The promise is rejected if the video is paused before it starts.
    this.video.play().catch(() => undefined);
  }

  pause() {
    this.video.pause();
  }

  seek(frame: number) {
    if (this.seeking) {
      this.waiting = frame;
      return;
    }
    clearTimeout(this.timer);
    this.requested = frame;
    this.video.currentTime = middleOfFrame(this.times, frame - this.offset);
  }

  setSpeed(speed: number) {
    this.video.playbackRate = speed;
  }

  close() {
    clearTimeout(this.timer);
    this.video.cancelVideoFrameCallback(this.callback);
    this.video.onseeked = this.video.onended = this.video.onerror = null;
    this.video.removeAttribute("src");
    this.video.load();
  }
}

/** Frames without images, at a constant rate. */
export class ClockSource implements Source {
  onframe: (shown: Shown) => void = () => undefined;
  onend: () => void = () => undefined;
  onerror: (error: Error) => void = () => undefined;
  readonly seeking = false;
  private frame = 0;
  private speed = 1;
  private request = 0;

  constructor(private readonly rate: number) {}

  play() {
    this.pause();
    const first = this.frame;
    const start = performance.now();
    const tick = () => {
      const elapsed = (performance.now() - start) / 1000;
      const frame = first + Math.floor(elapsed * this.rate * this.speed);
      this.request = requestAnimationFrame(tick);
      if (frame !== this.frame) this.show(frame);
    };
    this.request = requestAnimationFrame(tick);
  }

  pause() {
    cancelAnimationFrame(this.request);
    this.request = 0;
  }

  seek(frame: number) {
    this.show(frame);
    // The receiver pauses at the last frame.
    if (this.request !== 0) this.play();
  }

  setSpeed(speed: number) {
    this.speed = speed;
    if (this.request !== 0) this.play();
  }

  close() {
    this.pause();
  }

  private show(frame: number) {
    this.frame = frame;
    this.onframe({ frame, image: null });
  }
}

export class Player {
  /** Number of the frame on the screen. */
  frame = $state(0);
  /** The first frame is on the screen. */
  ready = $state(false);
  playing = $state(false);
  looped = $state(false);
  shown: Shown | null = null;
  /** Requested frame that is not on the screen yet. */
  private target = $state<number | null>(null);
  /** Playback continues after the slider is released. */
  private resume = false;

  constructor(
    readonly first: number,
    readonly last: number,
    private readonly source: Source,
    private readonly draw: (shown: Shown) => void,
    start = first,
  ) {
    this.frame = first;
    source.onframe = (shown) => this.receive(shown);
    source.onend = () => {
      if (this.playing) this.finish(true);
    };
    this.goTo(start);
  }

  /** Requested frame, or the one on the screen. */
  get position() {
    return this.target ?? this.frame;
  }

  /** The screen still shows another frame than the requested one. */
  get late() {
    return this.position !== this.frame;
  }

  play() {
    if (this.position >= this.last) this.goTo(this.first);
    this.playing = true;
    this.source.play();
  }

  pause() {
    this.playing = false;
    this.source.pause();
  }

  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }

  goTo(frame: number) {
    this.target = clamp(Math.round(frame), this.first, this.last);
    this.source.seek(this.target);
  }

  step(frames: number) {
    this.pause();
    this.goTo(this.position + frames);
  }

  /** Follow a dragged slider. Playback waits until `release`. */
  drag(frame: number) {
    if (this.playing) {
      this.pause();
      this.resume = true;
    }
    this.goTo(frame);
  }

  release() {
    if (this.resume && this.position < this.last) this.play();
    this.resume = false;
  }

  setSpeed(speed: number) {
    this.source.setSpeed(speed);
  }

  close() {
    this.source.close();
    this.shown?.image?.close();
    this.shown = null;
  }

  private receive(shown: Shown) {
    const inside = shown.frame >= this.first && shown.frame <= this.last;
    // During a seek, a frame can still be from the old position.
    const arrived = this.playing && !this.source.seeking;
    if (inside) {
      this.shown?.image?.close();
      this.shown = shown;
      this.frame = shown.frame;
      if (arrived || shown.frame === this.target) this.target = null;
      this.draw(shown);
      this.ready = true;
    } else {
      shown.image?.close();
    }
    if (arrived && shown.frame >= this.last) this.finish(shown.frame > this.last);
  }

  /** `skipped` tells that the last frame was not shown. */
  private finish(skipped: boolean) {
    if (this.looped && this.last > this.first) {
      this.goTo(this.first);
      this.source.play();
      return;
    }
    this.pause();
    if (skipped) this.goTo(this.last);
  }
}
