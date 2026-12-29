<script lang="ts">
  import * as Field from "$lib/components/ui/field";
  import { Switch } from "$lib/components/ui/switch";

  let { label, checked = $bindable() }: { label: string; checked: boolean } = $props();
  const id = $props.id();
</script>

<Field.Field orientation="horizontal" class="w-fit">
  <Switch {id} bind:checked />
  <Field.Label for={id}>{label}</Field.Label>
</Field.Field>
