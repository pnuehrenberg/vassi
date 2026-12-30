<!-- Checkbox for a value that is True or False. A click stores it at once. -->
<script lang="ts">
  import { Checkbox } from "$lib/components/ui/checkbox";
  import * as Field from "$lib/components/ui/field";
  import type { App } from "$lib/app.svelte.ts";
  import { cellValue } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";

  let { app, column, row }: { app: App; column: Column; row: number } = $props();
  let error = $state<string | null>(null);

  /** State of the checkbox until all of its edits are stored. */
  let pending = $state<boolean | null>(null);
  let requests = 0;
  async function check(checked: boolean) {
    pending = checked;
    requests += 1;
    error = await app.edit(column, row, checked ? "True" : "False");
    requests -= 1;
    if (requests === 0) pending = null;
  }
</script>

<Checkbox
  aria-label={column.title}
  bind:checked={
    () => pending ?? cellValue(column, row) === "True", (checked) => void check(checked)
  }
/>
{#if error}<Field.Error>{error}</Field.Error>{/if}
