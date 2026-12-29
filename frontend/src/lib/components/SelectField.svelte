<!-- `Select` with a label. -->
<script lang="ts" generics="Value extends string | number">
  import * as Field from "$lib/components/ui/field";
  import Select, { type Option } from "./Select.svelte";

  interface Props {
    label: string;
    value: Value;
    options: Option<Value>[];
  }
  let { label, value = $bindable(), options }: Props = $props();
  const id = $props.id();
</script>

<Field.Field>
  <Field.Label for={id}>{label}</Field.Label>
  <Select {id} class="w-full" bind:value {options} />
</Field.Field>
