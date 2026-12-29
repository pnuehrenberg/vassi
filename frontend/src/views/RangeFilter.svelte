<!-- Limits of a column with numbers, as values or as quantiles. -->
<script lang="ts">
  import * as Field from "$lib/components/ui/field";
  import { Slider } from "$lib/components/ui/slider";
  import NumberInput from "$lib/components/NumberInput.svelte";
  import SwitchField from "$lib/components/SwitchField.svelte";
  import type { Filter } from "$lib/api.ts";
  import type { Choices } from "$lib/filters.ts";
  import { plainNotation, rangeStep } from "$lib/numbers.ts";
  import { INDEX } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";
  import { timeNotation, unitsOf } from "$lib/time.ts";
  import { clamp } from "$lib/timeline.ts";

  interface Props {
    column: Column;
    filter: Filter | undefined;
    choices: Choices;
    onchange: (filter: Filter | undefined) => void;
  }
  let { column, filter, choices, onchange }: Props = $props();
  const SLIDER_STEPS = 1000;
  /** The filter before the last use of the switch, for the way back. */
  let previous: Filter | undefined;

  const quantiles = $derived(filter?.type === "quantiles");
  const limits = $derived(quantiles ? { min: 0, max: 1 } : choices);
  const whole = $derived(!quantiles && column.kind === "int");
  const step = $derived(whole ? 1 : rangeStep(limits.min, limits.max));
  const notation = $derived(
    column.units && !quantiles
      ? timeNotation(unitsOf(limits.max), Math.min(step, 0.1))
      : plainNotation(whole, 3),
  );
  const range = $derived.by(() => {
    const { min, max } = limits;
    if (!filter || filter.type === "values") return { lower: min, upper: max };
    const inside = (value: number | null, open: number) => clamp(value ?? open, min, max);
    return { lower: inside(filter.lower, min), upper: inside(filter.upper, max) };
  });

  function setQuantiles(on: boolean) {
    const next = previous;
    previous = filter;
    onchange(next ?? (on ? { type: "quantiles", lower: 0, upper: 1 } : undefined));
  }

  /** The other limit stays as it is, also if other filters hide its value at the moment. */
  function setLimit(side: "lower" | "upper", value: number) {
    if (quantiles) {
      onchange({ type: "quantiles", ...range, [side]: value });
      return;
    }
    const { lower, upper } = filter?.type === "range" ? filter : { lower: null, upper: null };
    const open = side === "lower" ? value <= limits.min : value >= limits.max;
    onchange({ type: "range", lower, upper, [side]: open ? null : value });
  }

  // The slider moves in whole steps, which stand for equal parts of the range.
  const width = $derived(limits.max - limits.min);
  const steps = $derived(whole ? Math.max(1, Math.min(width, SLIDER_STEPS)) : SLIDER_STEPS);
  const toStep = (value: number) =>
    width > 0 ? Math.round(((value - limits.min) / width) * steps) : 0;
  function toValue(step: number): number {
    const value = limits.min + (width * step) / steps;
    return whole ? Math.round(value) : value;
  }
</script>

<Field.Group class="p-2.5">
  {#if column.key !== INDEX}
    <SwitchField label="Quantiles" bind:checked={() => quantiles, setQuantiles} />
  {/if}
  <Slider
    type="multiple"
    role="group"
    aria-label="Range"
    min={0}
    max={steps}
    step={1}
    disabled={width === 0}
    bind:value={
      () => [toStep(range.lower), toStep(range.upper)],
      ([lower = 0, upper = steps]: number[]) => {
        if (lower !== toStep(range.lower)) setLimit("lower", toValue(lower));
        if (upper !== toStep(range.upper)) setLimit("upper", toValue(upper));
      }
    }
  />
  <div class="flex gap-2">
    <NumberInput
      label="From"
      min={limits.min}
      max={range.upper}
      {step}
      {whole}
      {notation}
      bind:value={() => range.lower, (value) => setLimit("lower", value)}
    />
    <NumberInput
      label="To"
      min={range.lower}
      max={limits.max}
      {step}
      {whole}
      {notation}
      bind:value={() => range.upper, (value) => setLimit("upper", value)}
    />
  </div>
</Field.Group>
