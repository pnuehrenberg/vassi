import { afterEach, expect, test, vi } from "vitest";
import { ClockSource, Player, UnsupportedVideo, VideoSource } from "./player.svelte.ts";
import type { Shown, Source } from "./player.svelte.ts";

afterEach(() => void vi.useRealTimers());

class FakeSource implements Source {
  onframe: (shown: Shown) => void = () => undefined;
  onend: () => void = () => undefined;
  onerror = () => undefined;
  seeks: number[] = [];
  running = false;
  seeking = false;
  play = () => void (this.running = true);
  pause = () => void (this.running = false);
  seek = (frame: number) => void this.seeks.push(frame);
  setSpeed = () => undefined;
  close = () => undefined;
  show(frame: number) {
    const image = { close: vi.fn() };
    this.onframe({ frame, image: image as unknown as VideoFrame });
    return image;
  }
}

function setup() {
  const source = new FakeSource();
  const drawn: number[] = [];
  const player = new Player(10, 20, source, ({ frame }) => drawn.push(frame));
  return { source, drawn, player };
}

test("frames outside the range are not drawn, and every image is closed", () => {
  const { source, drawn, player } = setup();
  const images = [9, 10, 11, 21].map((frame) => source.show(frame));
  expect(drawn).toEqual([10, 11]);
  expect(images.map(({ close }) => close.mock.calls.length)).toEqual([1, 1, 0, 1]);
  player.close();
  expect(images[2]!.close).toHaveBeenCalledOnce();
});

test("playback stops at the last frame", () => {
  const { source, player } = setup();
  player.play();
  source.show(20);
  expect([player.playing, source.running, player.frame]).toEqual([false, false, 20]);
  expect(source.seeks).toEqual([10]);
});

test("the last frame is requested if playback has skipped it", () => {
  const { source, player } = setup();
  player.play();
  source.show(19);
  source.show(21);
  expect(player.playing).toBe(false);
  expect(source.seeks).toEqual([10, 20]);
});

test("playback stops if the video ends before its last frame was reported", () => {
  const { source, player } = setup();
  player.play();
  source.show(18);
  source.onend();
  expect(player.playing).toBe(false);
  expect(source.seeks).toEqual([10, 20]);
});

test("looped playback continues from the first frame, also after the end of the video", () => {
  const { source, player } = setup();
  player.looped = true;
  player.play();
  source.show(20);
  source.running = false;
  source.onend();
  expect([player.playing, source.running]).toEqual([true, true]);
  expect(source.seeks).toEqual([10, 10, 10]);
});

test("quick steps add up before the frames are shown", () => {
  const { source, player } = setup();
  source.show(10);
  player.step(1);
  player.step(1);
  player.step(100);
  expect(source.seeks).toEqual([10, 11, 12, 20]);
});

test("a step starts from a frame that was shown after the pause", () => {
  const { source, player } = setup();
  source.show(10);
  player.play();
  source.show(14);
  player.pause();
  source.show(15);
  player.step(1);
  expect(source.seeks.at(-1)).toBe(16);
});

test("the position does not go back to frames that arrive late", () => {
  const { source, player } = setup();
  source.show(10);
  player.play();
  source.show(11);
  source.seeking = true;
  const positions = [14, 15, 16].flatMap((frame) => {
    player.drag(frame);
    const before = player.position;
    source.show(frame - 2);
    return [before, player.position];
  });
  expect(positions).toEqual([14, 14, 15, 15, 16, 16]);
  expect([player.frame, player.late]).toEqual([14, true]);
  expect(player.playing).toBe(false);
  player.release();
  source.show(13);
  expect([player.playing, player.position]).toEqual([true, 16]);
  source.seeking = false;
  source.show(17);
  expect([player.position, player.late]).toEqual([17, false]);
});

test("a slider that is released at the end does not start again", () => {
  const { source, player } = setup();
  player.play();
  player.drag(20);
  source.show(20);
  player.release();
  expect([player.playing, player.position]).toEqual([false, 20]);
});

test("a frame from before a jump does not end the playback", () => {
  const { source, player } = setup();
  player.play();
  player.goTo(12);
  source.seeking = true;
  source.show(20);
  expect(player.playing).toBe(true);
  source.seeking = false;
  source.show(12);
  expect([player.playing, player.position]).toEqual([true, 12]);
});

test("playback without a video stops at the end, also after a jump", () => {
  const requests = new Map<number, () => void>();
  let last = 0;
  vi.stubGlobal("requestAnimationFrame", (tick: () => void) => (requests.set(++last, tick), last));
  vi.stubGlobal("cancelAnimationFrame", (request: number) => requests.delete(request));
  const player = new Player(10, 20, new ClockSource(30), () => undefined);
  player.play();
  player.goTo(12);
  expect([player.playing, requests.size]).toEqual([true, 1]);
  player.goTo(20);
  expect([player.playing, requests.size]).toEqual([false, 0]);
});

test("a player can start at any frame of the range", () => {
  const starts = [15, 99].map((start) => {
    const source = new FakeSource();
    new Player(10, 20, source, () => undefined, start);
    return source.seeks;
  });
  expect(starts).toEqual([[15], [20]]);
});

/** A video whose seeks end when the test says so. The frame number is the time. */
class FakeVideo {
  onloadedmetadata = () => undefined;
  onseeked = () => undefined;
  onerror = () => undefined;
  error: { code: number; message: string } | null = null;
  videoWidth = 1;
  paused = true;
  seeking = false;
  shown = 0;
  private time = 0;
  requestVideoFrameCallback = () => 0;
  cancelVideoFrameCallback = () => undefined;
  removeAttribute = () => undefined;
  load = () => undefined;
  play = () => Promise.resolve();
  get currentTime() {
    return this.time;
  }
  set currentTime(time: number) {
    this.time = time;
    this.seeking = true;
  }
  /** The picture is there, but the event is still to come. */
  arrive() {
    this.shown = Math.floor(this.time);
    this.seeking = false;
  }
}

async function openVideo() {
  vi.stubGlobal(
    "VideoFrame",
    class {
      timestamp: number;
      constructor(video: FakeVideo) {
        this.timestamp = video.shown * 1e6;
      }
    },
  );
  const video = new FakeVideo();
  const times = Float64Array.from({ length: 10 }, (_, frame) => frame);
  const opened = VideoSource.open(video as unknown as HTMLVideoElement, "", times, 0);
  video.onloadedmetadata();
  const source = await opened;
  const frames: number[] = [];
  const errors: string[] = [];
  source.onframe = ({ frame }) => frames.push(frame);
  source.onerror = (error) =>
    errors.push(
      error instanceof UnsupportedVideo ? `unsupported: ${error.message}` : error.message,
    );
  return { video, source, frames, errors };
}

test("a seek waits for the event of the seek before it", async () => {
  const { video, source, frames, errors } = await openVideo();
  source.seek(3);
  video.arrive();
  source.seek(5);
  source.seek(7);
  video.onseeked();
  expect(source.seeking).toBe(true);
  video.arrive();
  video.onseeked();
  expect([frames.at(-1), errors, source.seeking]).toEqual([7, [], false]);
});

test("a frame that a seek does not reach is an error", async () => {
  vi.useFakeTimers();
  const { video, source, errors } = await openVideo();
  source.seek(3);
  video.arrive();
  video.shown = 2;
  video.onseeked();
  vi.runAllTimers();
  expect(errors).toEqual(["unsupported: the browser does not show frame 3"]);
});

test("the picture of a seek can come after its event", async () => {
  vi.useFakeTimers();
  const { video, source, frames, errors } = await openVideo();
  source.seek(3);
  video.onseeked();
  video.arrive();
  vi.runAllTimers();
  expect([frames, errors]).toEqual([[0, 3], []]);
});

test.each<[string, (source: VideoSource) => void]>([
  ["a seek", (source) => source.seek(5)],
  ["playback", (source) => source.play()],
  ["closing the video", (source) => source.close()],
])("%s ends the wait for a picture", async (_, next) => {
  vi.useFakeTimers();
  const { video, source, errors } = await openVideo();
  source.seek(3);
  video.onseeked();
  next(source);
  video.shown = 5;
  vi.runAllTimers();
  expect(errors).toEqual([]);
});

test("a file that cannot be decoded completely is unsupported", async () => {
  vi.stubGlobal("MediaError", { MEDIA_ERR_NETWORK: 2, MEDIA_ERR_DECODE: 3 });
  const { video, errors } = await openVideo();
  for (const code of [2, 3]) {
    video.error = { code, message: `error ${code}` };
    video.onerror();
  }
  expect(errors).toEqual(["error 2", "unsupported: error 3"]);
});
