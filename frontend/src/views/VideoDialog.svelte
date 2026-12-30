<!-- Playback of the video around one observation, with the tracks and labels in front of it. -->
<script lang="ts">
  import ArrowDownIcon from "@lucide/svelte/icons/arrow-down";
  import ArrowLeftIcon from "@lucide/svelte/icons/arrow-left";
  import ArrowRightIcon from "@lucide/svelte/icons/arrow-right";
  import ArrowRightFromLineIcon from "@lucide/svelte/icons/arrow-right-from-line";
  import ArrowRightToLineIcon from "@lucide/svelte/icons/arrow-right-to-line";
  import ArrowUpIcon from "@lucide/svelte/icons/arrow-up";
  import ChevronLeftIcon from "@lucide/svelte/icons/chevron-left";
  import ChevronRightIcon from "@lucide/svelte/icons/chevron-right";
  import DotIcon from "@lucide/svelte/icons/dot";
  import DownloadIcon from "@lucide/svelte/icons/download";
  import MaximizeIcon from "@lucide/svelte/icons/maximize";
  import MinimizeIcon from "@lucide/svelte/icons/minimize";
  import PauseIcon from "@lucide/svelte/icons/pause";
  import PlayIcon from "@lucide/svelte/icons/play";
  import RepeatIcon from "@lucide/svelte/icons/repeat";
  import SettingsIcon from "@lucide/svelte/icons/settings-2";
  import SkipBackIcon from "@lucide/svelte/icons/skip-back";
  import SkipForwardIcon from "@lucide/svelte/icons/skip-forward";
  import StepBackIcon from "@lucide/svelte/icons/step-back";
  import StepForwardIcon from "@lucide/svelte/icons/step-forward";
  import XIcon from "@lucide/svelte/icons/x";
  import { BitsConfig } from "bits-ui";
  import { tick, untrack } from "svelte";
  import * as Dialog from "$lib/components/ui/dialog";
  import { Progress } from "$lib/components/ui/progress";
  import { Slider } from "$lib/components/ui/slider";
  import { Spinner } from "$lib/components/ui/spinner";
  import type { App } from "$lib/app.svelte.ts";
  import ErrorAlert from "$lib/components/ErrorAlert.svelte";
  import IconButton from "$lib/components/IconButton.svelte";
  import Select from "$lib/components/Select.svelte";
  import { highlightColor } from "$lib/overlay.ts";
  import { groupUnits } from "$lib/table.ts";
  import { formatTime } from "$lib/time.ts";
  import { Viewer } from "$lib/viewer.svelte.ts";
  import EditMenu from "./EditMenu.svelte";
  import RenderSettings from "./RenderSettings.svelte";

  interface Props {
    app: App;
    row: number;
    onmove: (row: number) => void;
    onclose: () => void;
  }
  let { app, row, onmove, onclose }: Props = $props();
  const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4];

  const viewer = untrack(() => new Viewer(app, () => row));
  let content = $state<HTMLElement | null>(null);
  let screen = $state.raw<HTMLElement>();
  /** The part of the dialog without the settings. */
  let main = $state.raw<HTMLElement>();
  let menu = $state<EditMenu>();
  let fullscreen = $state(false);
  let showSettings = $state(false);
  const player = $derived(viewer.player);
  const ready = $derived(player?.ready ?? false);
  const units = $derived(groupUnits(app.data, app.rates));
  /** The columns in the menu. The start and the stop have buttons. */
  const editable = $derived(
    app.shownColumns.filter(({ key, editable }) => editable && key !== "start" && key !== "stop"),
  );
  /** Place among the rows that pass the filters, in the order of the table. */
  const place = $derived(app.view.rows.indexOf(row));

  function move(step: number) {
    const next = app.view.rows[place + step];
    if (next === undefined) return;
    app.view.show(next);
    onmove(next);
  }

  /** Move the start or the stop of the observation to the frame of the slider. */
  async function setBoundary(key: "start" | "stop") {
    const column = app.columns.find((candidate) => candidate.key === key);
    if (!player?.ready || !column?.editable) return;
    viewer.problem = await app.edit(column, row, player.position);
  }

  /** The next keys belong to the video. In fullscreen mode, `content` cannot have the focus. */
  const focusVideo = () => (fullscreen ? screen : content)?.focus();

  /** Close the settings, or the dialog without them. */
  function close() {
    if (!showSettings) return onclose();
    showSettings = false;
    focusVideo();
  }

  async function onfullscreenchange() {
    fullscreen = screen?.matches(":fullscreen") ?? false;
    await tick();
    // Chrome takes the focus from `content` when the mode starts.
    const focused = (content?.getRootNode() as ShadowRoot | undefined)?.activeElement;
    if (!focused || focused === content || focused === screen) focusVideo();
  }

  /** Whether the keys belong to the video. Settings and lists use them differently. */
  const isControl = (target: HTMLElement) =>
    target === content || target === screen || main?.contains(target);

  /** Runs before the handlers of the controls, because the slider also uses the arrow keys. */
  function onkeydowncapture(event: KeyboardEvent) {
    const target = event.target as HTMLElement;
    if (!isControl(target)) return;
    const steps: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1 };
    const moves: Record<string, number> = { ArrowUp: -1, ArrowDown: 1 };
    const step = steps[event.key];
    const by = moves[event.key];
    // A focused button is pressed by the space bar, and a list is opened by the arrow keys.
    if (step) player?.step(event.shiftKey ? 10 * step : step);
    else if (by && !target.ariaHasPopup) move(by);
    else if (event.ctrlKey || event.metaKey || event.altKey) return;
    else if (event.key.toLowerCase() === "i") void setBoundary("start");
    else if (event.key.toLowerCase() === "o") void setBoundary("stop");
    else if (event.key.toLowerCase() === "e") menu?.show();
    else if (event.key === " " && !target.closest("button")) player?.toggle();
    else return;
    event.preventDefault();
    event.stopPropagation();
  }

  /** After a click on a button, the space bar plays the video instead of pressing it again. */
  function onclick(event: MouseEvent) {
    const button = (event.target as HTMLElement).closest("button");
    if (event.detail > 0 && button && isControl(button) && !button.ariaHasPopup) focusVideo();
  }

  /** Time of a frame as in the table, also if the table shows frames. */
  function clock(frame: number): string {
    const seconds = frame / viewer.rate;
    if (app.settings.table.timeUnit === "seconds") return `${seconds.toFixed(3)} s`;
    return formatTime(seconds, units[row]!);
  }
  const percent = (frame: number) =>
    player ? (100 * (frame - player.first)) / Math.max(1, player.last - player.first) : 0;
</script>

{#snippet track(played: boolean)}
  <div
    class="absolute inset-0 flex items-center"
    style:clip-path={played ? `inset(0 ${100 - percent(player?.position ?? 0)}% 0 0)` : null}
  >
    <div class={["absolute h-1 w-full rounded-full", played ? "bg-primary" : "bg-input"]}></div>
    {#each viewer.labels.filter(({ highlighted }) => highlighted) as label, index (index)}
      {#if player && label.stop >= player.first && label.start <= player.last}
        <div
          class={[
            "absolute h-2 min-w-1 rounded-full ring-1",
            played
              ? "ring-foreground/60 bg-(--color)"
              : "ring-foreground/25 bg-[color-mix(in_oklab,var(--color)_35%,var(--popover))]",
          ]}
          style:left="{percent(Math.max(label.start, player.first))}%"
          style:right="{100 - percent(Math.min(label.stop, player.last))}%"
          style:--color={viewer.settings.highlight
            ? highlightColor(label.category, viewer.settings)
            : "var(--primary)"}
        ></div>
      {/if}
    {/each}
  </div>
{/snippet}

<svelte:document {onfullscreenchange} />

<!-- The settings are beside the button that closes the dialog. They are closed first. -->
<Dialog.Root bind:open={() => true, close}>
  <Dialog.Content
    bind:ref={content}
    class={[
      "flex h-[min(46rem,96vh)]",
      showSettings
        ? "sm:max-w-[min(77rem,calc(100%-2rem))]"
        : "sm:max-w-[min(56rem,calc(100%-2rem))]",
    ]}
    {onkeydowncapture}
    {onclick}
    onOpenAutoFocus={(event) => {
      event.preventDefault();
      content?.focus();
    }}
  >
    <!-- In fullscreen mode, only this element is visible, and gets the keys. -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div
      bind:this={screen}
      tabindex={fullscreen ? -1 : null}
      class={[
        "bg-popover outline-none flex min-h-0 min-w-0 flex-1 flex-col gap-4 md:flex-row",
        { "p-4": fullscreen },
      ]}
    >
      <BitsConfig defaultPortalTo={fullscreen ? screen : undefined}>
        <div bind:this={main} class="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
          <Dialog.Header class="flex-row items-center justify-center">
            <IconButton
              label="Previous observation"
              key={ArrowUpIcon}
              obstacle={place <= 0 ? "This is the first observation in the table" : undefined}
              onclick={() => move(-1)}
            >
              <ChevronLeftIcon />
            </IconButton>
            <!-- With names of usual length, the button after them keeps its place. -->
            <div
              class="bg-muted flex min-w-60 flex-col items-center gap-1.5 rounded-lg px-3 pt-2.5 pb-1.5"
            >
              <Dialog.Title
                class={["flex items-center gap-1", { "line-through": app.deleted.has(row) }]}
              >
                {viewer.category}
                {#if viewer.pair.length > 0}<DotIcon class="size-4" aria-hidden />{/if}
                {#each viewer.pair as individual, index (index)}
                  {#if index > 0}<ArrowRightIcon class="size-4" aria-label="to" />{/if}
                  {individual}
                {/each}
              </Dialog.Title>
              <Dialog.Description>{viewer.group?.id ?? ""}</Dialog.Description>
            </div>
            <IconButton
              label="Next observation"
              key={ArrowDownIcon}
              obstacle={place >= app.view.rows.length - 1
                ? "This is the last observation in the table"
                : undefined}
              onclick={() => move(1)}
            >
              <ChevronRightIcon />
            </IconButton>
          </Dialog.Header>
          <ErrorAlert message={viewer.problem} onclose={() => (viewer.problem = null)} />
          <!-- As large as possible in the space that the controls leave. -->
          <div class="flex min-h-0 flex-1 items-center justify-center [container-type:size]">
            <div
              bind:this={viewer.stage}
              class="stage bg-muted relative overflow-hidden rounded-lg"
              style:aspect-ratio="{viewer.region.width} / {viewer.region.height}"
              style:width="min(100cqw, calc(100cqh * {viewer.region.width / viewer.region.height}))"
            >
              <!-- The video itself stays invisible. Its frames are copied to the canvas. -->
              <video
                bind:this={viewer.video}
                class="pointer-events-none absolute inset-0 size-full opacity-0"
                muted
                playsinline
                preload="auto"
              ></video>
              <canvas
                bind:this={viewer.picture}
                class={["picture absolute inset-0 size-full", { "opacity-25": !ready }]}
              ></canvas>
              <canvas
                bind:this={viewer.overlay}
                class={["overlay absolute inset-0 size-full", { "opacity-25": !ready }]}
              ></canvas>
              {#if ready && player?.late}
                <!-- After a delay, because the picture of most steps arrives at once. -->
                <div
                  class="bg-popover animate-in fade-in fill-mode-backwards absolute top-2 right-2 rounded-md p-1.5 delay-200"
                >
                  <Spinner />
                </div>
              {/if}
              {#if viewer.status && !ready}
                <div
                  class="text-muted-foreground absolute inset-0 flex flex-col items-center justify-center gap-2"
                  role="status"
                >
                  {viewer.status}&hellip;
                  {#if viewer.progress !== null}
                    <Progress class="bg-input w-1/2" value={100 * viewer.progress} />
                  {/if}
                </div>
              {/if}
            </div>
          </div>

          <!-- The slider only shows its handle. The part of the track before it is in full color. -->
          <div class="relative flex h-5 items-center">
            {@render track(false)}
            {@render track(true)}
            <!-- With `disabled`, the slider would miss that a drag ends while the video is loaded. -->
            <Slider
              type="single"
              role="group"
              aria-label="Frame"
              class={[
                "h-full **:data-[slot=slider-range]:bg-transparent **:data-[slot=slider-track]:bg-transparent",
                { "opacity-50": !player },
              ]}
              thumbPositioning="exact"
              min={player?.first ?? 0}
              max={player?.last ?? 1}
              step={1}
              bind:value={
                () => player?.position ?? 0,
                (frame: number) => {
                  if (player && frame !== player.position) player.drag(frame);
                }
              }
              onValueCommit={() => player?.release()}
            />
          </div>

          <div class="flex flex-wrap items-center">
            <IconButton
              label={player?.playing ? "Pause" : "Play"}
              key="Space"
              disabled={!player}
              onclick={() => player?.toggle()}
            >
              {#if player?.playing}<PauseIcon />{:else}<PlayIcon />{/if}
            </IconButton>
            <IconButton
              label="Start of the observation"
              disabled={!player}
              onclick={() => player?.goTo(viewer.start)}
            >
              <SkipBackIcon />
            </IconButton>
            <IconButton
              label="Previous frame"
              key={ArrowLeftIcon}
              disabled={!player}
              onclick={() => player?.step(-1)}
            >
              <StepBackIcon />
            </IconButton>
            <IconButton
              label="Next frame"
              key={ArrowRightIcon}
              disabled={!player}
              onclick={() => player?.step(1)}
            >
              <StepForwardIcon />
            </IconButton>
            <IconButton
              label="End of the observation"
              disabled={!player}
              onclick={() => player?.goTo(viewer.stop)}
            >
              <SkipForwardIcon />
            </IconButton>
            <IconButton
              label="Looped playback"
              pressed={viewer.looped}
              onclick={() => viewer.setLooped(!viewer.looped)}
            >
              <RepeatIcon />
            </IconButton>
            {#if !app.readOnly}
              <IconButton
                label="Start here"
                key="I"
                class="ml-3"
                disabled={!ready}
                obstacle={player && player.position > viewer.stop
                  ? "The start cannot be after the stop"
                  : undefined}
                onclick={() => void setBoundary("start")}
              >
                <ArrowRightFromLineIcon />
              </IconButton>
              <IconButton
                label="Stop here"
                key="O"
                disabled={!ready}
                obstacle={player && player.position < viewer.start
                  ? "The stop cannot be before the start"
                  : undefined}
                onclick={() => void setBoundary("stop")}
              >
                <ArrowRightToLineIcon />
              </IconButton>
              {#if editable.length > 0}
                <!-- An open menu must not stay open for another observation. -->
                {#key row}
                  <EditMenu
                    bind:this={menu}
                    {app}
                    columns={editable}
                    {row}
                    stage={viewer.stage}
                    onclose={focusVideo}
                  />
                {/key}
              {/if}
            {/if}
            <span class="mx-2 flex-1 tabular-nums">
              {#if player && ready}
                {clock(player.position)}
                <span class="frame text-muted-foreground ml-2" aria-busy={player.late}>
                  Frame {player.position}
                </span>
              {/if}
            </span>
            <Select
              aria-label="Speed"
              size="sm"
              bind:value={() => viewer.speed, (speed) => viewer.setSpeed(speed)}
              options={SPEEDS.map((speed) => ({ value: speed, label: `${speed}\u00d7` }))}
            />
            {#if viewer.download !== null}
              <Progress
                class="bg-input mx-2 w-24"
                aria-label="Progress of the download"
                value={100 * viewer.download}
              />
              <IconButton label="Cancel the download" onclick={() => viewer.cancelDownload()}>
                <XIcon />
              </IconButton>
            {:else if !app.readOnly}
              <IconButton
                label="Download with the overlay"
                disabled={!ready}
                onclick={() => void viewer.save()}
              >
                <DownloadIcon />
              </IconButton>
            {/if}
            <IconButton
              label={fullscreen ? "Leave fullscreen mode" : "Fullscreen"}
              onclick={() =>
                void (fullscreen ? document.exitFullscreen() : screen?.requestFullscreen())}
            >
              {#if fullscreen}<MinimizeIcon />{:else}<MaximizeIcon />{/if}
            </IconButton>
            <IconButton
              label="Render settings"
              pressed={showSettings}
              onclick={() => (showSettings = !showSettings)}
            >
              <SettingsIcon />
            </IconButton>
          </div>
        </div>
        <!-- The settings are as wide as the dialog grows. The video keeps its size. -->
        {#if showSettings}
          <RenderSettings
            {app}
            {fullscreen}
            keypointColumn={viewer.column}
            category={viewer.category}
          />
        {/if}
      </BitsConfig>
    </div>
  </Dialog.Content>
</Dialog.Root>
