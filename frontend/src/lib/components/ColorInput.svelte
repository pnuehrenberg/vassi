<!-- Field for a color. The popover contains an area for saturation and brightness, and the hue. -->
<script lang="ts">
  import PipetteIcon from "@lucide/svelte/icons/pipette";
  import { Button } from "$lib/components/ui/button";
  import * as Field from "$lib/components/ui/field";
  import * as InputGroup from "$lib/components/ui/input-group";
  import * as Popover from "$lib/components/ui/popover";
  import { Slider } from "$lib/components/ui/slider";
  import { hexToHsv, hsvToHex, isHex } from "$lib/color.ts";
  import type { Hsv } from "$lib/color.ts";
  import { clamp } from "$lib/timeline.ts";

  let { label, value = $bindable() }: { label: string; value: string } = $props();
  const id = $props.id();
  const KEY_STEP = 0.01;

  // Shades of gray do not have a hue, so the last one is kept.
  let chosen = $state.raw<Hsv>({ hue: 0, saturation: 0, value: 0 });
  const color = $derived(hsvToHex(chosen) === value.toUpperCase() ? chosen : hexToHsv(value));
  let text = $derived(value.toUpperCase());

  function set(changes: Partial<Hsv>) {
    chosen = { ...color, ...changes };
    value = hsvToHex(chosen);
  }

  function pick(event: PointerEvent & { currentTarget: HTMLElement }) {
    if (event.buttons !== 1) return;
    const { left, top, width, height } = event.currentTarget.getBoundingClientRect();
    set({
      saturation: clamp((event.clientX - left) / width, 0, 1),
      value: clamp(1 - (event.clientY - top) / height, 0, 1),
    });
  }

  function onkeydown(event: KeyboardEvent) {
    const size = event.shiftKey ? 10 * KEY_STEP : KEY_STEP;
    const { saturation, value: brightness } = color;
    if (event.key === "ArrowLeft") set({ saturation: clamp(saturation - size, 0, 1) });
    else if (event.key === "ArrowRight") set({ saturation: clamp(saturation + size, 0, 1) });
    else if (event.key === "ArrowDown") set({ value: clamp(brightness - size, 0, 1) });
    else if (event.key === "ArrowUp") set({ value: clamp(brightness + size, 0, 1) });
    else return;
    event.preventDefault();
  }

  async function pickFromScreen(EyeDropper: NonNullable<Window["EyeDropper"]>) {
    // The promise is rejected if the user presses Escape.
    const picked = await new EyeDropper().open().catch(() => null);
    if (picked) value = picked.sRGBHex.toUpperCase();
  }
</script>

<Field.Field>
  <Field.Label for={id}>{label}</Field.Label>
  <Popover.Root>
    <Popover.Trigger>
      {#snippet child({ props })}
        <Button {...props} {id} variant="outline" class="justify-start gap-1.5 px-2 text-xs">
          <span class="ring-foreground/10 size-4 rounded-sm ring-1" style:background={value}></span>
          <span class="tabular-nums">{value.toUpperCase()}</span>
        </Button>
      {/snippet}
    </Popover.Trigger>
    <Popover.Content class="w-56">
      <div
        class="ring-foreground/10 focus-visible:ring-ring/50 relative h-32 cursor-crosshair touch-none rounded-md ring-1 outline-none focus-visible:ring-3"
        style:background="linear-gradient(to top, #000, transparent), linear-gradient(to right,
        #fff, hsl({color.hue} 100% 50%))"
        role="slider"
        tabindex="0"
        aria-label="Saturation and brightness"
        aria-valuenow={Math.round(100 * color.saturation)}
        aria-valuetext="Saturation {Math.round(100 * color.saturation)}%, brightness {Math.round(
          100 * color.value,
        )}%"
        onpointerdown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          pick(event);
        }}
        onpointermove={pick}
        {onkeydown}
      >
        <span
          class="pointer-events-none absolute size-3.5 -translate-1/2 rounded-full border-2 border-white shadow-sm ring-1 ring-black/30"
          style:left="{100 * color.saturation}%"
          style:top="{100 - 100 * color.value}%"
          style:background={value}
        ></span>
      </div>
      <Slider
        type="single"
        role="group"
        aria-label="Hue"
        class="**:data-[slot=slider-range]:bg-transparent **:data-[slot=slider-track]:h-2.5! **:data-[slot=slider-track]:bg-[linear-gradient(to_right,red,yellow,lime,cyan,blue,magenta,red)]"
        min={0}
        max={359}
        step={1}
        bind:value={
          () => Math.round(color.hue),
          (hue: number) => hue !== Math.round(color.hue) && set({ hue })
        }
      />
      <InputGroup.Root>
        <InputGroup.Input
          aria-label="Hexadecimal color"
          spellcheck={false}
          bind:value={text}
          onchange={() => {
            const hex = text.startsWith("#") ? text : `#${text}`;
            if (isHex(hex)) value = hex.toUpperCase();
            text = value.toUpperCase();
          }}
        />
        {#if window.EyeDropper}
          {const EyeDropper = window.EyeDropper}
          <InputGroup.Addon align="inline-end">
            <InputGroup.Button
              size="icon-xs"
              aria-label="Pick a color from the screen"
              onclick={() => void pickFromScreen(EyeDropper)}
            >
              <PipetteIcon />
            </InputGroup.Button>
          </InputGroup.Addon>
        {/if}
      </InputGroup.Root>
    </Popover.Content>
  </Popover.Root>
</Field.Field>
