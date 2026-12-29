<!-- Table of observations with sorting, filters, editing and pages. -->
<script lang="ts">
  import ArrowDownIcon from "@lucide/svelte/icons/arrow-down";
  import ArrowUpIcon from "@lucide/svelte/icons/arrow-up";
  import ChevronFirstIcon from "@lucide/svelte/icons/chevron-first";
  import ChevronLastIcon from "@lucide/svelte/icons/chevron-last";
  import ChevronLeftIcon from "@lucide/svelte/icons/chevron-left";
  import ChevronRightIcon from "@lucide/svelte/icons/chevron-right";
  import ChevronsUpDownIcon from "@lucide/svelte/icons/chevrons-up-down";
  import PlayIcon from "@lucide/svelte/icons/play";
  import Trash2Icon from "@lucide/svelte/icons/trash-2";
  import Undo2Icon from "@lucide/svelte/icons/undo-2";
  import { mergeProps } from "bits-ui";
  import { Button } from "$lib/components/ui/button";
  import * as Kbd from "$lib/components/ui/kbd";
  import * as Table from "$lib/components/ui/table";
  import type { Id } from "$lib/api.ts";
  import type { App } from "$lib/app.svelte.ts";
  import { INDEX, isQuantity } from "$lib/table.ts";
  import { ROW_HEIGHT } from "$lib/tableview.svelte.ts";
  import Hint from "$lib/components/Hint.svelte";
  import IconButton from "$lib/components/IconButton.svelte";
  import RoundedTable from "$lib/components/RoundedTable.svelte";
  import Select from "$lib/components/Select.svelte";
  import Cell from "./Cell.svelte";
  import FilterMenu from "./FilterMenu.svelte";
  import RowHistory from "./RowHistory.svelte";

  interface Props {
    app: App;
    fullscreen: boolean;
    onplay: (row: number) => void;
  }
  let { app, fullscreen, onplay }: Props = $props();
  /** Without transparency, because the first and the last column stay in front of the others. */
  const ROW_COLORS =
    "[--row:var(--background)] hover:[--row:var(--row-hover)] has-aria-expanded:[--row:var(--row-hover)] bg-(--row) hover:bg-(--row) has-aria-expanded:bg-(--row)";
  /**
   * The first and the last column stay in place while the others are scrolled. A shadow covers the
   * gap that rounding can leave at the edge of the table. Unlike a wider cell, it does not need
   * space. The last column is one pixel inside, as the table does not always end at a whole pixel.
   * A line separates them from the others while these are partly behind them.
   */
  const FIXED =
    "sticky z-1 bg-inherit after:absolute after:inset-y-0 after:hidden after:w-px after:bg-border";
  const FIXED_LEFT = `${FIXED} left-0 shadow-[-2px_0_var(--row)] after:right-0 in-data-hidden-left:after:block`;
  const FIXED_RIGHT = `${FIXED} right-px shadow-[2px_0_var(--row)] after:left-0 in-data-hidden-right:after:block`;
  const PAGE_SIZES = [5, 10, 15, 25, 50, 100];

  let height = $state(0);
  $effect.pre(() => {
    app.tableHeight = fullscreen ? height : null;
  });

  const settings = $derived(app.settings.table);
  const view = $derived(app.view);
  const columns = $derived(app.columns.filter(({ key }) => !settings.hiddenColumns.includes(key)));

  const deletable = $derived(settings.allowDeleting || app.deleted.size > 0);
  async function setDeleted(row: number, deleted: boolean) {
    app.error = await app.setDeleted(row, deleted);
  }

  /** The other individuals of the group, or `undefined` if they are not known. */
  function recipients(row: number): Id[] | undefined {
    const individuals = app.group(app.value("group", row) ?? "")?.individuals ?? [];
    const others = individuals.filter((id) => `${id}` !== `${app.value("actor", row)}`);
    return others.length > 0 ? others : undefined;
  }
</script>

<RoundedTable class={fullscreen ? "min-h-0 flex-1" : "max-h-[80vh]"} bind:height>
  <Table.Header class="sticky top-0 z-10">
    <Table.Row class={ROW_COLORS}>
      {#each columns as column (column.key)}
        {const position = $derived(view.order.findIndex(({ key }) => key === column.key))}
        {const descending = $derived(view.order[position]?.descending ?? false)}
        <Table.Head
          aria-sort={position < 0 ? "none" : descending ? "descending" : "ascending"}
          class={column.key === INDEX ? FIXED_LEFT : ""}
        >
          <div class={["flex items-center", { "-mr-1.5 justify-end": isQuantity(column) }]}>
            <Hint>
              {#snippet target(attributes)}
                <Button
                  variant="ghost"
                  size="sm"
                  class="-ml-2.5"
                  {...mergeProps(attributes, {
                    onclick: (event: MouseEvent) => view.sortBy(column.key, event.shiftKey),
                  })}
                >
                  {column.title}
                  <!-- The arrow and the number do not change the width of the column. -->
                  <span class="relative">
                    {#if position < 0}<ChevronsUpDownIcon class="text-muted-foreground" />
                    {:else if descending}<ArrowDownIcon />{:else}<ArrowUpIcon />{/if}
                    {#if position >= 0 && view.order.length > 1}
                      <span class="absolute -top-1 left-full text-[0.65rem] leading-none">
                        {position + 1}
                      </span>
                    {/if}
                  </span>
                </Button>
              {/snippet}
              Click to sort, add further columns with <Kbd.Root>Shift</Kbd.Root>
            </Hint>
            <FilterMenu {app} {column} />
          </div>
        </Table.Head>
      {/each}
      <Table.Head class={[FIXED_RIGHT, "text-[0.8rem]"]}>Actions</Table.Head>
    </Table.Row>
  </Table.Header>
  <Table.Body>
    <!-- When the rows are replaced, an open menu must not stay open for another row. -->
    {#each view.shown as row (`${app.tableId} ${row}`)}
      <Table.Row class={ROW_COLORS} style="height: {ROW_HEIGHT}px">
        {#each columns as column (column.key)}
          <Table.Cell
            class={[
              column.key === INDEX && FIXED_LEFT,
              isQuantity(column) && "text-right tabular-nums",
              app.deleted.has(row) && "text-muted-foreground **:line-through line-through",
            ]}
          >
            <Cell
              {column}
              {row}
              choices={column.key === "recipient" ? recipients(row) : undefined}
              onedit={(value) => app.edit(column, row, value)}
              onremove={(label) => app.removeLabel(column, label)}
            />
          </Table.Cell>
        {/each}
        <!-- As wide as all buttons. The columns keep their place after the first edit. -->
        <Table.Cell class={FIXED_RIGHT}>
          <div class={["flex", deletable ? "w-21" : "w-14"]}>
            <IconButton label="Show the video" size="icon-sm" onclick={() => onplay(row)}>
              <PlayIcon />
            </IconButton>
            {#if app.deleted.has(row)}
              <IconButton
                label="Restore this row"
                size="icon-sm"
                onclick={() => void setDeleted(row, false)}
              >
                <Undo2Icon />
              </IconButton>
            {:else if settings.allowDeleting}
              <IconButton
                label="Delete this row"
                size="icon-sm"
                onclick={() => void setDeleted(row, true)}
              >
                <Trash2Icon />
              </IconButton>
            {/if}
            <RowHistory {app} {row} />
          </div>
        </Table.Cell>
      </Table.Row>
    {:else}
      <Table.Row>
        <Table.Cell colspan={columns.length + 1} class="text-muted-foreground h-24 text-center">
          No matching observations
        </Table.Cell>
      </Table.Row>
    {/each}
  </Table.Body>
</RoundedTable>

<div class="flex flex-wrap items-center justify-end gap-2">
  {#if view.outdated}
    <span class="mr-auto flex items-center gap-2" role="status">
      Filters and sorting are from before your edit.
      <Button variant="outline" size="sm" onclick={() => view.update()}>Apply again</Button>
    </span>
  {/if}
  {#if !fullscreen}
    <span class="flex items-center gap-2">
      Rows per page
      <Select
        aria-label="Rows per page"
        size="sm"
        bind:value={settings.rowsPerPage}
        options={PAGE_SIZES.map((size) => ({ value: size, label: `${size}` }))}
        onchange={() => view.goTo(0)}
      />
    </span>
  {/if}
  <span class="count tabular-nums">
    {view.shown.length === 0 ? 0 : view.first + 1}-{view.first + view.shown.length} of {view.rows
      .length}
  </span>
  <div class="flex">
    <IconButton label="First page" disabled={view.page === 0} onclick={() => view.goTo(0)}>
      <ChevronFirstIcon />
    </IconButton>
    <IconButton
      label="Previous page"
      disabled={view.page === 0}
      onclick={() => view.goTo(view.page - 1)}
    >
      <ChevronLeftIcon />
    </IconButton>
    <IconButton
      label="Next page"
      disabled={view.page === view.lastPage}
      onclick={() => view.goTo(view.page + 1)}
    >
      <ChevronRightIcon />
    </IconButton>
    <IconButton
      label="Last page"
      disabled={view.page === view.lastPage}
      onclick={() => view.goTo(view.lastPage)}
    >
      <ChevronLastIcon />
    </IconButton>
  </div>
</div>
