<!-- Choice of one of a few options. The list appears when the field is clicked. -->
<script lang="ts" module>
  export interface Option<Value> {
    value: Value;
    label: string;
  }
</script>

<script lang="ts" generics="Value extends string | number">
  import type { ComponentProps } from "svelte";
  import * as Select from "$lib/components/ui/select";

  interface Props extends Pick<
    ComponentProps<typeof Select.Trigger>,
    "id" | "class" | "size" | "aria-label"
  > {
    value: Value;
    options: Option<Value>[];
    onchange?: (value: Value) => void;
  }
  let { value = $bindable(), options, onchange, ...trigger }: Props = $props();
  const shown = $derived(options.find((option) => option.value === value)?.label ?? `${value}`);

  // The component only knows texts.
  function choose(text: string) {
    const option = options.find((candidate) => `${candidate.value}` === text);
    if (!option) return;
    value = option.value;
    onchange?.(option.value);
  }
</script>

<Select.Root type="single" bind:value={() => `${value}`, choose}>
  <Select.Trigger {...trigger}>
    <span data-slot="select-value" class="truncate">{shown}</span>
  </Select.Trigger>
  <Select.Content>
    <Select.Group>
      {#each options as option (option.value)}
        <Select.Item value={`${option.value}`} label={option.label} />
      {/each}
    </Select.Group>
  </Select.Content>
</Select.Root>
