<!-- Edits of a row. The row can go back to the state before any of them. -->
<script lang="ts">
  import ArrowRightIcon from "@lucide/svelte/icons/arrow-right";
  import HistoryIcon from "@lucide/svelte/icons/history";
  import UndoIcon from "@lucide/svelte/icons/undo-2";
  import * as Field from "$lib/components/ui/field";
  import * as Popover from "$lib/components/ui/popover";
  import type { App } from "$lib/app.svelte.ts";
  import IconButton from "$lib/components/IconButton.svelte";
  import PopoverButton from "$lib/components/PopoverButton.svelte";
  import { columnTitle, formatValue } from "$lib/table.ts";

  let { app, row }: { app: App; row: number } = $props();
  const changes = $derived(app.history[row] ?? []);
  const unit = $derived(app.settings.table.timeUnit);
  let error = $state<string | null>(null);

  /** A value as the table shows it. */
  function shown(key: string, value: number | string | null): string {
    if (value === null) return "\u2013";
    const column = app.columns.find((candidate) => candidate.key === key)!;
    const factor = column.factors?.[row] ?? 1;
    return formatValue(column, row, typeof value === "number" ? value * factor : value) || "\u2013";
  }
</script>

{#if changes.length > 0}
  <PopoverButton label="Edits of this row" size="icon-sm">
    {#snippet icon()}<HistoryIcon />{/snippet}
    {#snippet children(close)}
      <Popover.Header>
        <Popover.Title>Edits of this row</Popover.Title>
      </Popover.Header>
      <ol class="flex max-h-64 flex-col-reverse gap-2 overflow-auto">
        {#each changes as { column, before, after }, index (index)}
          <li class="flex items-center justify-between gap-2">
            <div class="min-w-0">
              <div class="text-muted-foreground truncate text-xs">{columnTitle(column, unit)}</div>
              <!-- Only a value that is too long for the rest of the line is cut. -->
              <div
                class="grid grid-cols-[minmax(0,auto)_auto_minmax(0,auto)] items-center justify-start gap-1"
              >
                <span class="truncate">{shown(column, before)}</span>
                <ArrowRightIcon class="size-3.5" aria-label="to" />
                <span class="truncate">{shown(column, after)}</span>
              </div>
            </div>
            <IconButton
              label={index === changes.length - 1
                ? "Undo this edit"
                : "Undo this and all later edits"}
              size="icon-sm"
              onclick={async () => {
                error = await app.revert(row, index);
                if (error === null && index === 0) close();
              }}
            >
              <UndoIcon />
            </IconButton>
          </li>
        {/each}
      </ol>
      {#if error}<Field.Error>{error}</Field.Error>{/if}
    {/snippet}
  </PopoverButton>
{/if}
