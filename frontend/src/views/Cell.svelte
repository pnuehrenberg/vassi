<!-- Value of a cell. A click opens an input for it. -->
<script lang="ts">
  import PlusIcon from "@lucide/svelte/icons/plus";
  import { Button } from "$lib/components/ui/button";
  import { Checkbox } from "$lib/components/ui/checkbox";
  import * as Field from "$lib/components/ui/field";
  import * as InputGroup from "$lib/components/ui/input-group";
  import * as Popover from "$lib/components/ui/popover";
  import type { Id } from "$lib/api.ts";
  import Hint from "$lib/components/Hint.svelte";
  import NumberField from "$lib/components/NumberField.svelte";
  import OptionList from "$lib/components/OptionList.svelte";
  import {
    cellValue,
    formatCell,
    inputNotation,
    inputStep,
    parseInput,
    unusedLabels,
  } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";

  interface Props {
    column: Column;
    row: number;
    /** The only values that can be chosen. */
    choices?: Id[] | undefined;
    /** Store a value. The result is an error message, or `null`. */
    onedit: (value: Id) => Promise<string | null>;
    /** Remove an unused label. The result is an error message, or `null`. */
    onremove: (label: string) => Promise<string | null>;
  }
  let { column, row, choices, onedit, onremove }: Props = $props();
  const id = $props.id();
  let open = $state(false);
  let input = $state("");
  let created = $state("");
  let creator = $state<HTMLInputElement | null>(null);
  let error = $state<string | null>(null);

  const text = $derived(formatCell(column, row));
  const value = $derived(cellValue(column, row));

  const notation = $derived(inputNotation(column, row));
  const initial = $derived(
    typeof value !== "number" ? value : Number.isNaN(value) ? "" : notation.format(value),
  );

  /** The element of the text while it is pointed at, if the cell is too narrow for it. */
  let cutOff = $state.raw<HTMLElement | null>(null);
  function point({ currentTarget: element, type }: Event & { currentTarget: HTMLElement }) {
    // The focus after a click on something else is not a reason for a tooltip.
    const pointed = type === "pointerenter" || element.matches(":focus-visible");
    cutOff = pointed && element.scrollWidth > element.clientWidth ? element : null;
  }
  const leave = () => (cutOff = null);

  /** State of the checkbox until all of its edits are stored. */
  let pending = $state<boolean | null>(null);
  let requests = 0;
  async function check(checked: boolean) {
    pending = checked;
    requests += 1;
    error = await onedit(checked ? "True" : "False");
    requests -= 1;
    if (requests === 0) pending = null;
  }

  async function submit(entered: string) {
    const parsed = parseInput(column, row, entered);
    // An unchanged text is not stored, because it can have fewer decimal places than the value.
    if (entered === initial) error = null;
    else error = "error" in parsed ? parsed.error : await onedit(parsed.value);
    if (error === null) open = false;
  }
</script>

{#if column.kind === "checkbox"}
  <Checkbox
    aria-label={column.title}
    bind:checked={() => pending ?? value === "True", (checked) => void check(checked)}
  />
  {#if error}<Field.Error>{error}</Field.Error>{/if}
{:else if !column.editable}
  {text}
{:else}
  <Popover.Root
    bind:open={
      () => open,
      (shown) => {
        open = shown;
        input = initial;
        created = "";
        error = null;
      }
    }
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
    {#if choices || column.kind === "category"}
      <Popover.Content
        align="start"
        class="gap-0 p-0"
        onOpenAutoFocus={(event) => {
          if (choices || column.categories.some((label) => label !== "")) return;
          event.preventDefault();
          creator?.focus();
        }}
      >
        <OptionList
          label={column.title}
          options={(choices ?? column.categories).map((choice) => ({
            value: `${choice}`,
            label: `${choice}`,
          }))}
          selected={[`${value}`]}
          onselect={(chosen) => void submit(chosen)}
          unused={choices ? [] : unusedLabels(column)}
          onremove={async (label) => (error = await onremove(label))}
        />
        {#if !choices}
          <form
            class="border-t"
            onsubmit={(event) => {
              event.preventDefault();
              if (created.trim() !== "") void submit(created.trim());
            }}
          >
            <InputGroup.Root class="border-0 bg-transparent! ring-0!">
              <InputGroup.Input
                aria-label="New value"
                placeholder="New value"
                autocomplete="off"
                bind:ref={creator}
                bind:value={created}
              />
              <InputGroup.Addon><PlusIcon class="opacity-50" /></InputGroup.Addon>
              <InputGroup.Addon align="inline-end">
                <!-- With `disabled`, the whole field would be pale. -->
                <InputGroup.Button
                  type="submit"
                  class="aria-disabled:opacity-50"
                  aria-disabled={created.trim() === ""}
                >
                  Add
                </InputGroup.Button>
              </InputGroup.Addon>
            </InputGroup.Root>
          </form>
        {/if}
        {#if error}<Field.Error class="border-t p-2.5">{error}</Field.Error>{/if}
      </Popover.Content>
    {:else}
      <Popover.Content align="start">
        <form
          onsubmit={(event) => {
            event.preventDefault();
            void submit(input);
          }}
        >
          <Field.Field data-invalid={error !== null}>
            <Field.Label for={id}>{column.title}</Field.Label>
            <div class="flex gap-2">
              <NumberField
                {id}
                invalid={error !== null}
                step={inputStep(column, row)}
                whole={column.kind === "int"}
                {notation}
                bind:text={input}
              />
              <Button type="submit">Save</Button>
            </div>
            {#if error}<Field.Error>{error}</Field.Error>{/if}
          </Field.Field>
        </form>
      </Popover.Content>
    {/if}
  </Popover.Root>
{/if}
