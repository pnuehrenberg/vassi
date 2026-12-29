<!-- `Checkbox` with a label. -->
<script lang="ts">
  import { Checkbox } from "$lib/components/ui/checkbox";
  import * as Field from "$lib/components/ui/field";

  let { label, checked = $bindable() }: { label: string; checked: boolean } = $props();
  const id = $props.id();
</script>

<Field.Field orientation="horizontal">
  <Checkbox {id} bind:checked />
  <Field.Label for={id} class="font-normal">{label}</Field.Label>
</Field.Field>
