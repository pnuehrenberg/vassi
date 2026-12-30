<!-- Checkbox for a value that is True or False. A click stores it at once. -->
<script lang="ts">
  import { Checkbox } from "$lib/components/ui/checkbox";
  import * as Field from "$lib/components/ui/field";
  import type { App } from "$lib/app.svelte.ts";
  import { cellValue } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";

  interface Props {
    app: App;
    column: Column;
    row: number;
    /** The element around it has the state for screen readers, and calls `toggle` after a click. */
    passive?: boolean;
  }
  let { app, column, row, passive = false }: Props = $props();
  let error = $state<string | null>(null);

  /** State of the checkbox until all of its edits are stored. */
  let pending = $state<boolean | null>(null);
  let requests = 0;
  const checked = $derived(pending ?? cellValue(column, row) === "True");

  async function check(next: boolean) {
    pending = next;
    requests += 1;
    error = await app.edit(column, row, next ? "True" : "False");
    requests -= 1;
    if (requests === 0) pending = null;
  }

  export const isChecked = () => checked;
  export const toggle = () => void check(!checked);
</script>

<Checkbox
  {...passive ? { inert: true } : { "aria-label": column.title }}
  bind:checked={() => checked, (next) => void (passive || check(next))}
/>
{#if error}<Field.Error>{error}</Field.Error>{/if}
