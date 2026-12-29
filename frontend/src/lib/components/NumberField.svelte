<!--
  Input for a number with buttons for one step up and down. The arrow keys do the same, with Shift
  ten steps, and with Alt a tenth of a step. Home and End go to the limits. If the text has several
  parts, such as minutes and seconds, a step changes the part at the cursor.
-->
<script lang="ts">
  import ChevronDownIcon from "@lucide/svelte/icons/chevron-down";
  import ChevronUpIcon from "@lucide/svelte/icons/chevron-up";
  import { tick } from "svelte";
  import * as InputGroup from "$lib/components/ui/input-group";
  import { onlyNumbers, plainNotation } from "$lib/numbers.ts";
  import type { Notation } from "$lib/numbers.ts";
  import { clamp } from "$lib/timeline.ts";

  interface Props {
    id: string;
    /** Text in the input, which does not have to be a number yet. */
    text: string;
    min?: number;
    max?: number;
    step?: number;
    whole?: boolean;
    /** How the number is written. */
    notation?: Notation;
    invalid?: boolean;
    /** The input is finished, or a step was made. */
    onchange?: () => void;
  }
  let {
    id,
    text = $bindable(),
    min = -Infinity,
    max = Infinity,
    step = 1,
    whole = false,
    notation = plainNotation(whole),
    invalid = false,
    onchange,
  }: Props = $props();
  const REPEAT_DELAY = 400;
  const REPEAT_INTERVAL = 60;
  let timer: ReturnType<typeof setTimeout> | undefined;
  /** The text was typed, and `onchange` was not called for it. */
  let typed = false;
  let input = $state<HTMLInputElement | null>(null);

  const value = $derived(notation.parse(text));

  function set(next: number) {
    text = notation.format(clamp(next, min, max), text);
    typed = false;
    onchange?.();
  }
  /** In place of the `change` event, which browsers do not send for a text from a script. */
  function finish() {
    if (typed) onchange?.();
    typed = false;
  }

  function move(steps: number) {
    const from = Number.isNaN(value) ? 0 : value;
    if (!input?.matches(":focus") || !("parts" in notation)) {
      set(from + steps * step);
      return;
    }
    const { selectionStart: start, selectionEnd: end } = input;
    const parts = notation.parts(text);
    const index = parts.findIndex((part) => part.start <= start! && end! <= part.end);
    // Counted from the end, because a larger time can have a new part at the start.
    const position = index - parts.length;
    set(from + steps * (parts[index]?.size ?? step));
    void selectAgain(index < 0 ? null : position);
  }

  /** Select the part that has changed, or everything. */
  async function selectAgain(position: number | null) {
    await tick();
    const part = position !== null && "parts" in notation && notation.parts(text).at(position);
    if (part) input?.setSelectionRange(part.start, part.end);
    else input?.select();
  }

  function onkeydown(event: KeyboardEvent) {
    const steps = event.shiftKey ? 10 : event.altKey && !whole ? 0.1 : 1;
    if (event.key === "ArrowUp") move(steps);
    else if (event.key === "ArrowDown") move(-steps);
    else if (event.key === "PageUp") move(10);
    else if (event.key === "PageDown") move(-10);
    else if (event.key === "Home" && Number.isFinite(min)) set(min);
    else if (event.key === "End" && Number.isFinite(max)) set(max);
    else {
      if (event.key === "Enter") finish();
      return;
    }
    event.preventDefault();
  }

  /** Repeat a step until the button is released. */
  function repeat(steps: number, delay = REPEAT_DELAY) {
    move(steps);
    timer = setTimeout(() => repeat(steps, REPEAT_INTERVAL), delay);
  }
  const release = () => clearTimeout(timer);
  $effect(() => release);
</script>

<svelte:window onpointerup={release} onpointercancel={release} onblur={release} />

{#snippet button(label: string, steps: number, disabled: boolean)}
  <InputGroup.Button
    class={[
      "dark:hover:bg-input h-auto min-h-0 w-6 flex-1 px-0 [&>svg]:size-3!",
      steps > 0 ? "rounded-b-xs" : "rounded-t-xs",
      { "opacity-50": disabled },
    ]}
    tabindex={-1}
    aria-label={label}
    aria-disabled={disabled}
    onpointerdown={(event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      repeat(steps);
    }}
  >
    {#if steps > 0}<ChevronUpIcon />{:else}<ChevronDownIcon />{/if}
  </InputGroup.Button>
{/snippet}

<InputGroup.Root>
  <InputGroup.Input
    bind:ref={input}
    {id}
    role="spinbutton"
    aria-valuenow={Number.isNaN(value) ? undefined : value}
    aria-valuemin={Number.isFinite(min) ? min : undefined}
    aria-valuemax={Number.isFinite(max) ? max : undefined}
    aria-invalid={invalid}
    inputmode={whole ? "numeric" : "decimal"}
    autocomplete="off"
    onbeforeinput={onlyNumbers(notation)}
    {onkeydown}
    onfocus={(event) => event.currentTarget.select()}
    oninput={() => (typed = true)}
    onblur={finish}
    bind:value={text}
  />
  <!-- The gap to the edge is the same on all sides. The outer corners follow those of the field. -->
  <InputGroup.Addon align="inline-end" class="self-stretch py-0.5 pr-0.5">
    <div class="flex h-full flex-col gap-0.5">
      {@render button("Increase", 1, value >= max)}
      {@render button("Decrease", -1, value <= min)}
    </div>
  </InputGroup.Addon>
</InputGroup.Root>
