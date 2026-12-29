<!-- `NumberField` with a label, for a number within limits. -->
<script lang="ts">
  import * as Field from "$lib/components/ui/field";
  import { plainNotation } from "$lib/numbers.ts";
  import type { Notation } from "$lib/numbers.ts";
  import { clamp } from "$lib/timeline.ts";
  import NumberField from "./NumberField.svelte";

  interface Props {
    label: string;
    value: number;
    min: number;
    max: number;
    step?: number;
    whole?: boolean;
    notation?: Notation;
  }
  let {
    label,
    value = $bindable(),
    min,
    max,
    step = 1,
    whole = false,
    notation = plainNotation(whole, 3),
  }: Props = $props();
  const id = $props.id();
  let text = $derived(notation.format(value));

  function change() {
    const number = notation.parse(text);
    if (Number.isFinite(number)) value = clamp(number, min, max);
    text = notation.format(value);
  }
</script>

<Field.Field>
  <Field.Label for={id}>{label}</Field.Label>
  <NumberField {id} {min} {max} {step} {whole} {notation} bind:text onchange={change} />
</Field.Field>
