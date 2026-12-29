/** Only some browsers have it, and only on secure pages. */
interface EyeDropper {
  open(): Promise<{ sRGBHex: string }>;
}

interface Window {
  EyeDropper?: new () => EyeDropper;
}
