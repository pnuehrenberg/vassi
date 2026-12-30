<!-- Value of a cell. A click opens an input for it. -->
<script lang="ts">
  import * as Popover from "$lib/components/ui/popover";
  import type { App } from "$lib/app.svelte.ts";
  import Hint from "$lib/components/Hint.svelte";
  import { formatCell } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";
  import CellCheckbox from "./CellCheckbox.svelte";
  import CellEditor from "./CellEditor.svelte";

  let { app, column, row }: { app: App; column: Column; row: number } = $props();
  let open = $state(false);
  /** Each opening creates the editor anew, also while the closed one still fades out. */
  let openings = $state(0);
  let editor = $state<CellEditor>();
  const text = $derived(formatCell(column, row));

  /** The element of the text while it is pointed at, if the cell is too narrow for it. */
  let cutOff = $state.raw<HTMLElement | null>(null);
  function point({ currentTarget: element, type }: Event & { currentTarget: HTMLElement }) {
    // The focus after a click on something else is not a reason for a tooltip.
    const pointed = type === "pointerenter" || element.matches(":focus-visible");
    cutOff = pointed && element.scrollWidth > element.clientWidth ? element : null;
  }
  const leave = () => (cutOff = null);
</script>

{#if column.kind === "checkbox"}
  <CellCheckbox {app} {column} {row} />
{:else if !column.editable}
  {text}
{:else}
  <Popover.Root
    bind:open
    onOpenChange={(shown) => {
      if (shown) openings += 1;
    }}
  >
    <!-- The button fills the cell without its padding. -->
    <Popover.Trigger
      class="focus-visible:ring-ring/50 -m-2 block h-11 w-[calc(100%+1rem)] max-w-84 cursor-pointer truncate px-2 [text-align:inherit] underline-offset-4 outline-none hover:underline focus-visible:ring-3 focus-visible:ring-inset aria-expanded:underline"
      aria-label="Edit {column.title}"
      onpointerenter={point}
      onpointerleave={leave}
      onfocus={point}
      onblur={leave}
    >
      {text === "" ? "\u2013" : text}
    </Popover.Trigger>
    <!-- Only created when it is needed. A tooltip for each cell would make large pages slow. -->
    {#if cutOff && !open}
      <Hint anchor={cutOff}><span class="wrap-anywhere">{text}</span></Hint>
    {/if}
    <Popover.Content
      align="start"
      collisionPadding={8}
      class="max-h-(--bits-popover-content-available-height) p-0"
      onOpenAutoFocus={(event) => {
        event.preventDefault();
        editor?.focus();
      }}
    >
      {#key openings}
        <CellEditor bind:this={editor} {app} {column} {row} ondone={() => (open = false)} />
      {/key}
    </Popover.Content>
  </Popover.Root>
{/if}
