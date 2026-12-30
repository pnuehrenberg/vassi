<!-- Input for a value: a list of labels, which can get new ones, or a field for a number. -->
<script lang="ts">
  import PlusIcon from "@lucide/svelte/icons/plus";
  import { untrack } from "svelte";
  import { Button } from "$lib/components/ui/button";
  import * as Field from "$lib/components/ui/field";
  import * as InputGroup from "$lib/components/ui/input-group";
  import type { App } from "$lib/app.svelte.ts";
  import NumberField from "$lib/components/NumberField.svelte";
  import OptionList from "$lib/components/OptionList.svelte";
  import { cellValue, inputNotation, inputStep, parseInput, unusedLabels } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";

  interface Props {
    app: App;
    column: Column;
    row: number;
    /** The title is above the editor already. */
    titled?: boolean;
    /** The value is stored, or was not changed. */
    ondone: () => void;
  }
  let { app, column, row, titled = false, ondone }: Props = $props();
  const id = $props.id();
  let root = $state.raw<HTMLElement | null>(null);
  let creator = $state<HTMLInputElement | null>(null);

  /** The other individuals of the group, if they are known. A recipient is one of them. */
  const choices = $derived.by(() => {
    if (column.key !== "recipient") return undefined;
    const individuals = app.group(app.value("group", row) ?? "")?.individuals ?? [];
    const others = individuals.filter((id) => `${id}` !== `${app.value("actor", row)}`);
    return others.length > 0 ? others : undefined;
  });
  const value = $derived(cellValue(column, row));
  const notation = $derived(inputNotation(column, row));
  const initial = $derived(
    typeof value !== "number" ? value : Number.isNaN(value) ? "" : notation.format(value),
  );
  let input = $state(untrack(() => initial));
  let created = $state("");
  let error = $state<string | null>(null);

  async function submit(entered: string) {
    const parsed = parseInput(column, row, entered);
    // An unchanged text is not stored, because it can have fewer decimal places than the value.
    if (entered === initial) error = null;
    else error = "error" in parsed ? parsed.error : await app.edit(column, row, parsed.value);
    // The user can have closed the editor in the meantime, and opened another one.
    if (error === null && root) ondone();
  }

  /** Focus the search or the number. Without a label to choose, focus the field for a new one. */
  export function focus() {
    const labeled = column.categories.some((label) => label !== "");
    const first = (labeled ? null : creator) ?? root?.querySelector("input");
    first?.focus({ preventScroll: true });
    // The list scrolls to the current label before its height is limited to the window.
    requestAnimationFrame(() =>
      root?.querySelector("[data-selected]")?.scrollIntoView({ block: "nearest" }),
    );
  }
</script>

<!-- If the space is low, only the list of the labels gets smaller. -->
<div bind:this={root} class="flex min-h-0 flex-col">
  {#if choices || column.kind === "category"}
    <OptionList
      label={column.title}
      options={(choices ?? column.categories).map((choice) => ({
        value: `${choice}`,
        label: `${choice}`,
      }))}
      selected={[`${value}`]}
      onselect={(chosen) => void submit(chosen)}
      unused={choices ? [] : unusedLabels(column)}
      onremove={async (label) => (error = await app.removeLabel(column, label))}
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
  {:else}
    <form
      class="p-2.5"
      onsubmit={(event) => {
        event.preventDefault();
        void submit(input);
      }}
    >
      <Field.Field data-invalid={error !== null}>
        <Field.Label for={id} class={{ "sr-only": titled }}>{column.title}</Field.Label>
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
  {/if}
</div>
