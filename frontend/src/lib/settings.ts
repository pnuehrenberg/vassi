/** Settings of the display. They are stored in the project file. */

const TIME_UNITS = ["frames", "seconds", "time"] as const;
/** Times are shown in frames, in seconds, or as hh:mm:ss.mmm. */
export type TimeUnit = (typeof TIME_UNITS)[number];

export interface TableSettings {
  hiddenColumns: string[];
  timeUnit: TimeUnit;
  /** For each column, the columns whose filters limit the choices of its own filter. */
  filterDependencies: Record<string, string[]>;
  rowsPerPage: number;
  allowDeleting: boolean;
}

export interface RenderSettings {
  background: "video" | "color";
  backgroundColor: string;
  /** Height of downloads in pixels, and the largest one of converted videos. */
  convertedHeight: number | "original";
  convertAlways: boolean;
  /** Frame rate of groups without a video. */
  frameRate: number;
  intervalPadding: number;
  cropRoi: boolean;
  roiPadding: number;

  drawTrajectories: boolean;
  keypointColumn: string | null;
  /** `null` stands for all keypoints. */
  keypoints: number[] | null;
  /** `null` connects the keypoints in their order. */
  segments: [number, number][] | null;
  overlaySize: number;
  actorColor: string;
  recipientColor: string;
  otherColor: string;
  highlightActor: boolean;
  highlightRecipient: boolean;

  /** Observations whose label is shown: only the opened one, or all of the same dyad. */
  observations: "selected" | "dyad";
  drawLabel: boolean;
  textColor: string;
  boxColor: string;
  highlight: boolean;
  /** Highlighted observations: only the opened one, or all of the same category. */
  highlighted: "selected" | "category";
  highlightColor: string;
  categoryColors: Record<string, string>;
}

export interface Settings {
  table: TableSettings;
  render: RenderSettings;
}

export const defaultSettings = (): Settings => ({
  table: {
    hiddenColumns: [],
    timeUnit: "frames",
    filterDependencies: {
      actor: ["group"],
      recipient: ["group", "actor"],
    },
    rowsPerPage: 10,
    allowDeleting: false,
  },
  render: {
    background: "video",
    backgroundColor: "#FFFFFF",
    convertedHeight: "original",
    convertAlways: false,
    frameRate: 30,
    intervalPadding: 1,
    cropRoi: true,
    roiPadding: 100,
    drawTrajectories: true,
    keypointColumn: null,
    keypoints: null,
    segments: null,
    overlaySize: 5,
    actorColor: "#FF6965",
    recipientColor: "#65D4FF",
    otherColor: "#E6E6E6",
    highlightActor: false,
    highlightRecipient: false,
    observations: "dyad",
    drawLabel: true,
    textColor: "#000000",
    boxColor: "#FFFFFF",
    highlight: true,
    highlighted: "selected",
    highlightColor: "#FC0000",
    categoryColors: {},
  },
});

/** Settings from a project file, completed with the defaults. */
export function readSettings(stored: Record<string, unknown>): Settings {
  const { table, render } = defaultSettings();
  const settings = {
    table: { ...table, ...(stored["table"] as Partial<TableSettings> | undefined) },
    render: { ...render, ...(stored["render"] as Partial<RenderSettings> | undefined) },
  };
  // Older files can contain a unit that does not exist anymore.
  if (!TIME_UNITS.includes(settings.table.timeUnit)) settings.table.timeUnit = table.timeUnit;
  return settings;
}

/** Line segments between consecutive keypoints. */
export const chain = (keypoints: number[]): [number, number][] =>
  keypoints.slice(1).map((keypoint, index) => [keypoints[index]!, keypoint]);

/** The keypoints and segments to draw, limited to those that exist. */
export function drawnKeypoints(settings: RenderSettings, count: number) {
  const all = Array.from({ length: count }, (_, index) => index);
  const keypoints = (settings.keypoints ?? all).filter((keypoint) => keypoint < count);
  const segments = (settings.segments ?? chain(keypoints)).filter(
    ([start, end]) => keypoints.includes(start) && keypoints.includes(end),
  );
  return { keypoints, segments };
}
