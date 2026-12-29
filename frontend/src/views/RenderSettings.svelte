<!-- Settings of the video, the tracks and the labels. Changes are visible at once. -->
<script lang="ts">
  import { untrack } from "svelte";
  import { Button } from "$lib/components/ui/button";
  import * as Field from "$lib/components/ui/field";
  import * as Tabs from "$lib/components/ui/tabs";
  import type { App } from "$lib/app.svelte.ts";
  import ColorInput from "$lib/components/ColorInput.svelte";
  import MultiSelect from "$lib/components/MultiSelect.svelte";
  import NumberInput from "$lib/components/NumberInput.svelte";
  import type { Option } from "$lib/components/Select.svelte";
  import SelectField from "$lib/components/SelectField.svelte";
  import SwitchField from "$lib/components/SwitchField.svelte";
  import { highlightColor } from "$lib/overlay.ts";
  import { chain, defaultSettings, drawnKeypoints } from "$lib/settings.ts";

  interface Props {
    app: App;
    fullscreen: boolean;
    keypointColumn: string | null;
    /** Category of the opened observation. */
    category: string;
  }
  let { app, fullscreen, keypointColumn, category }: Props = $props();
  const HEIGHTS: Option<number | "original">[] = [
    { value: "original", label: "Original" },
    { value: 720, label: "HD (720p)" },
    { value: 1080, label: "Full HD (1080p)" },
    { value: 1520, label: "2.7k (1520p)" },
    { value: 2160, label: "4k (2160p)" },
  ];

  const before = untrack(() => $state.snapshot(app.settings.render));
  let selectedCategory = $derived(category);

  const settings = $derived(app.settings.render);
  const changed = $derived(JSON.stringify(settings) !== JSON.stringify(before));
  const columns = $derived(Object.keys(app.state?.keypoints ?? {}));
  const count = $derived(app.state?.keypoints[keypointColumn ?? ""] ?? 0);
  const drawn = $derived(drawnKeypoints(settings, count));
  const pairs = $derived(
    drawn.keypoints.flatMap((start, index) =>
      drawn.keypoints.slice(index + 1).map((end): [number, number] => [start, end]),
    ),
  );
  const segmentName = ([start, end]: [number, number]) => `${start} - ${end}`;

  function setKeypoints(keypoints: number[]) {
    const sorted = keypoints.toSorted((a, b) => a - b);
    settings.keypoints = sorted.length === count ? null : sorted;
    if (settings.segments === null) return;
    const kept = settings.segments.filter((pair) => pair.every((end) => sorted.includes(end)));
    settings.segments = kept;
  }

  function setSegments(names: string[]) {
    const simple = chain(drawn.keypoints).map(segmentName);
    const isChain = names.length === simple.length && names.every((name) => simple.includes(name));
    settings.segments = isChain ? null : pairs.filter((pair) => names.includes(segmentName(pair)));
  }
</script>

<!-- Only the fields are scrolled. -->
<div class="flex h-64 shrink-0 flex-col gap-4 md:h-auto md:w-80">
  <Tabs.Root value="video" class="min-h-0 flex-1 gap-3">
    <!-- In one line with the button that closes the dialog. Fullscreen mode is without it. -->
    <Tabs.List class={["w-full", { "md:-mt-2.5 md:w-[calc(100%-1.75rem)]": !fullscreen }]}>
      <Tabs.Trigger value="video">Video</Tabs.Trigger>
      <Tabs.Trigger value="tracks">Tracks</Tabs.Trigger>
      <Tabs.Trigger value="labels">Labels</Tabs.Trigger>
    </Tabs.List>

    <div class="-mx-1 min-h-0 flex-1 overflow-y-auto p-1">
      <Tabs.Content value="video">
        <Field.Group>
          <SelectField
            label="Background"
            bind:value={settings.background}
            options={[
              { value: "video", label: "Video" },
              { value: "color", label: "Color" },
            ]}
          />
          {#if settings.background === "color"}
            <ColorInput label="Color" bind:value={settings.backgroundColor} />
          {/if}
          <SwitchField label="Crop to the actor and recipient" bind:checked={settings.cropRoi} />
          <NumberInput
            label="Margin around the individuals (px)"
            bind:value={settings.roiPadding}
            min={0}
            max={10_000}
            whole
          />
          <NumberInput
            label="Time before and after (s)"
            bind:value={settings.intervalPadding}
            min={0}
            max={600}
          />
          <NumberInput
            label="Frame rate without a video"
            bind:value={settings.frameRate}
            min={0.1}
            max={1000}
          />
          {#if !app.readOnly}
            <SelectField
              label="Size of downloads and converted videos"
              bind:value={settings.convertedHeight}
              options={HEIGHTS}
            />
            <Field.Field>
              <SwitchField label="Always convert to H.264" bind:checked={settings.convertAlways} />
              <Field.Description>
                Otherwise, only videos that the browser cannot play are converted. Converted videos
                react faster to single steps.
              </Field.Description>
            </Field.Field>
          {/if}
        </Field.Group>
      </Tabs.Content>

      <Tabs.Content value="tracks">
        <Field.Group>
          <SwitchField label="Draw tracks" bind:checked={settings.drawTrajectories} />
          {#if settings.drawTrajectories}
            {#if columns.length > 1 && keypointColumn !== null}
              <SelectField
                label="Coordinates"
                bind:value={
                  () => keypointColumn,
                  (column) => {
                    settings.keypointColumn = column;
                    settings.keypoints = settings.segments = null;
                  }
                }
                options={columns.map((column) => ({ value: column, label: column }))}
              />
            {/if}
            <MultiSelect
              label="Keypoints"
              options={Array.from({ length: count }, (_, keypoint) => ({
                value: keypoint,
                label: `${keypoint}`,
              }))}
              selected={drawn.keypoints}
              onchange={setKeypoints}
            />
            <MultiSelect
              label="Segments"
              options={pairs.map((pair) => ({
                value: segmentName(pair),
                label: segmentName(pair),
              }))}
              selected={drawn.segments.map(segmentName)}
              onchange={setSegments}
            />
            <NumberInput label="Size (px)" bind:value={settings.overlaySize} min={0.1} max={100} />
            <div class="flex gap-4">
              <ColorInput label="Actor" bind:value={settings.actorColor} />
              <ColorInput label="Recipient" bind:value={settings.recipientColor} />
              <ColorInput label="Others" bind:value={settings.otherColor} />
            </div>
            <SwitchField label="Highlight the actor" bind:checked={settings.highlightActor} />
            <SwitchField
              label="Highlight the recipient"
              bind:checked={settings.highlightRecipient}
            />
          {/if}
        </Field.Group>
      </Tabs.Content>

      <Tabs.Content value="labels">
        <Field.Group>
          <SwitchField label="Draw labels" bind:checked={settings.drawLabel} />
          {#if settings.drawLabel}
            <div class="flex gap-4">
              <ColorInput label="Text" bind:value={settings.textColor} />
              <ColorInput label="Box" bind:value={settings.boxColor} />
            </div>
          {/if}
          <SelectField
            label="Labels of"
            bind:value={settings.observations}
            options={[
              { value: "dyad", label: "All observations of the pair" },
              { value: "selected", label: "The opened observation" },
            ]}
          />
          <SwitchField label="Highlight" bind:checked={settings.highlight} />
          {#if settings.highlight}
            <SelectField
              label="Highlighted observations"
              bind:value={settings.highlighted}
              options={[
                { value: "selected", label: "The opened observation" },
                { value: "category", label: "All of the same category" },
              ]}
            />
            <ColorInput label="Highlight color" bind:value={settings.highlightColor} />
            <SelectField
              label="Color of a single category"
              bind:value={selectedCategory}
              options={app.categories.map((name) => ({ value: name, label: name }))}
            />
            <div class="flex items-end gap-4">
              <ColorInput
                label="Color"
                bind:value={
                  () => highlightColor(selectedCategory, settings),
                  (color) => (settings.categoryColors[selectedCategory] = color)
                }
              />
              <!-- Always there. Otherwise, the first change would move the open color picker. -->
              <Button
                variant="outline"
                disabled={!Object.hasOwn(settings.categoryColors, selectedCategory)}
                onclick={() => delete settings.categoryColors[selectedCategory]}
              >
                Use the highlight color
              </Button>
            </div>
          {/if}
        </Field.Group>
      </Tabs.Content>
    </div>
  </Tabs.Root>
  <div class="flex justify-end gap-2">
    <Button
      variant="outline"
      disabled={!changed}
      onclick={() => Object.assign(settings, structuredClone(before))}
    >
      Undo changes
    </Button>
    <Button variant="outline" onclick={() => Object.assign(settings, defaultSettings().render)}>
      Reset to defaults
    </Button>
  </div>
</div>
