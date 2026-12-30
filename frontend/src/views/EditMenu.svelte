<!--
  Menu with the values of an observation. It opens at its button, or at the pointer after a right
  click on the video. The editor of a value replaces the lines.
-->
<script lang="ts">
  import ChevronLeftIcon from "@lucide/svelte/icons/chevron-left";
  import ChevronRightIcon from "@lucide/svelte/icons/chevron-right";
  import EllipsisVerticalIcon from "@lucide/svelte/icons/ellipsis-vertical";
  import { tick } from "svelte";
  import { on } from "svelte/events";
  import * as Command from "$lib/components/ui/command";
  import * as Popover from "$lib/components/ui/popover";
  import type { App } from "$lib/app.svelte.ts";
  import IconButton from "$lib/components/IconButton.svelte";
  import { formatCell } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";
  import CellCheckbox from "./CellCheckbox.svelte";
  import CellEditor from "./CellEditor.svelte";

  interface Props {
    app: App;
    /** The columns with a line. */
    columns: Column[];
    row: number;
    /** The element with the video. */
    stage: HTMLElement | undefined;
    onclose: () => void;
  }
  let { app, columns, row, stage, onclose }: Props = $props();
  const id = $props.id();
  let open = $state(false);
  /** Place of the right click, or `null` if the menu is at its button. */
  let pointer = $state.raw<DOMRect | null>(null);
  const anchor = $derived.by(() => {
    const place = pointer;
    return place && { getBoundingClientRect: () => place };
  });
  /** The side with more space. An editor can be larger than the lines, and stays on their side. */
  const side = $derived(pointer && pointer.y < innerHeight / 2 ? "bottom" : "top");
  /** Key of the column whose line is marked. */
  let marked = $state("");
  /** Key of the column whose editor is shown. */
  let editing = $state<string | null>(null);
  const edited = $derived(columns.find(({ key }) => key === editing));
  let content = $state<HTMLElement | null>(null);
  let list = $state<HTMLElement | null>(null);
  let editor = $state<CellEditor>();

  function focus() {
    if (edited) editor?.focus();
    else list?.focus({ preventScroll: true });
  }

  /** Show the editor of a column, or the lines. */
  async function edit(key: string | null) {
    editing = key;
    await tick();
    focus();
  }

  /** Open the menu at its button, or at a place in the window. */
  export function show(place: DOMRect | null = null) {
    pointer = place;
    marked = columns[0]!.key;
    open = true;
    void edit(null);
  }

  function oncontextmenu(event: MouseEvent) {
    const { target, clientX: x, clientY: y } = event;
    // The element around the open menu covers the whole page, see `app.css`.
    const covered =
      target === content?.parentElement &&
      (stage!.getRootNode() as ShadowRoot).elementsFromPoint(x, y).includes(stage!);
    if (!covered && !stage!.contains(target as Node)) return;
    event.preventDefault();
    // JupyterLab opens its menu if the page around the widget receives the event.
    event.stopPropagation();
    show(new DOMRect(x, y));
  }
  $effect(
    () =>
      stage &&
      on(stage.getRootNode(), "contextmenu", (event) => oncontextmenu(event as MouseEvent)),
  );

  /** The list itself only knows the arrow keys and Enter. */
  function onkeydown(event: KeyboardEvent) {
    if (event.key !== " ") return;
    event.preventDefault();
    list?.querySelector<HTMLElement>("[data-selected]")?.click();
  }
</script>

<Popover.Root bind:open={() => open, (shown) => (shown ? show() : (open = false))}>
  <Popover.Trigger>
    {#snippet child({ props })}
      <IconButton label="Edit values" key="E" {...props}><EllipsisVerticalIcon /></IconButton>
    {/snippet}
  </Popover.Trigger>
  <Popover.Content
    bind:ref={content}
    {side}
    align="start"
    collisionPadding={8}
    class="max-h-(--bits-popover-content-available-height) gap-0 p-0"
    customAnchor={anchor}
    onOpenAutoFocus={(event) => {
      event.preventDefault();
      focus();
    }}
    onCloseAutoFocus={(event) => {
      event.preventDefault();
      onclose();
    }}
  >
    {#if edited}
      <div class="flex items-center gap-1 border-b p-1 font-medium">
        <IconButton label="Back" size="icon-sm" onclick={() => void edit(null)}>
          <ChevronLeftIcon />
        </IconButton>
        {edited.title}
      </div>
      <CellEditor
        bind:this={editor}
        {app}
        column={edited}
        {row}
        titled
        ondone={() => (open = false)}
      />
    {:else}
      <Command.Root bind:value={marked} shouldFilter={false} {onkeydown}>
        <Command.List
          bind:ref={list}
          tabindex={0}
          aria-label="Edit values"
          aria-activedescendant="{id}-{columns.findIndex(({ key }) => key === marked)}"
        >
          {#each columns as column, index (column.key)}
            {let checkbox = $state<CellCheckbox>()}
            <Command.Item
              id="{id}-{index}"
              value={column.key}
              aria-checked={checkbox?.isChecked()}
              onSelect={() => (checkbox ? checkbox.toggle() : void edit(column.key))}
            >
              {column.title}
              <!-- An item with this element does not have a check mark. -->
              <Command.Shortcut
                class={[
                  "flex min-w-0 gap-1 text-right text-sm tracking-normal tabular-nums",
                  // An error is below the checkbox.
                  column.kind === "checkbox" ? "flex-col items-end" : "items-center",
                ]}
              >
                {#if column.kind === "checkbox"}
                  <CellCheckbox bind:this={checkbox} {app} {column} {row} passive />
                {:else}
                  <span class="truncate">{formatCell(column, row) || "\u2013"}</span>
                  <ChevronRightIcon />
                {/if}
              </Command.Shortcut>
            </Command.Item>
          {/each}
        </Command.List>
      </Command.Root>
    {/if}
  </Popover.Content>
</Popover.Root>
