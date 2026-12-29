<!-- Filter of a column, and the other columns whose filters limit its choices. -->
<script lang="ts">
  import FilterIcon from "@lucide/svelte/icons/filter";
  import FilterXIcon from "@lucide/svelte/icons/funnel-x";
  import { Button } from "$lib/components/ui/button";
  import * as Field from "$lib/components/ui/field";
  import type { App } from "$lib/app.svelte.ts";
  import CheckboxField from "$lib/components/CheckboxField.svelte";
  import MultiSelect from "$lib/components/MultiSelect.svelte";
  import OptionList, { toggled } from "$lib/components/OptionList.svelte";
  import PopoverButton from "$lib/components/PopoverButton.svelte";
  import { allDependencies } from "$lib/filters.ts";
  import { entryOf } from "$lib/records.ts";
  import { INDEX } from "$lib/table.ts";
  import type { Column } from "$lib/table.ts";
  import RangeFilter from "./RangeFilter.svelte";

  let { app, column }: { app: App; column: Column } = $props();

  const view = $derived(app.view);
  const filter = $derived(entryOf(view.filters, column.key));
  const active = $derived(view.filtered.active.has(column.key));
  const choices = $derived(view.filtered.choices[column.key]!);
  const chosen = $derived(filter?.type === "values" ? filter.selected : []);
  /** Selected values can be removed here even if other filters exclude them. */
  const offered = $derived([...new Set([...choices.values, ...chosen])].sort((a, b) => a - b));
  function choose(value: number) {
    const selected = toggled(chosen, value);
    view.setFilter(column.key, selected.length > 0 ? { type: "values", selected } : undefined);
  }

  const dependencies = $derived(app.settings.table.filterDependencies);
  // Without the columns that already depend on this one, the dependencies stay free of circles.
  const possible = $derived(
    app.columns.filter(
      ({ key }) =>
        key !== column.key && key !== INDEX && !allDependencies(dependencies, key).has(column.key),
    ),
  );
</script>

<PopoverButton
  label="Filter {column.title}"
  size="icon-sm"
  pressed={active}
  class={active ? "" : "text-muted-foreground"}
  contentClass="gap-0 p-0"
>
  {#snippet icon()}<FilterIcon />{/snippet}
  {#snippet children(close)}
    {#if column.kind === "checkbox"}
      <Field.Group class="gap-3 p-2.5">
        {#each offered as value (value)}
          <CheckboxField
            label={column.categories[value] === "True" ? "Checked" : "Not checked"}
            bind:checked={() => chosen.includes(value), () => choose(value)}
          />
        {/each}
      </Field.Group>
    {:else if column.selectable}
      <OptionList
        label={column.title}
        options={offered.map((value) => ({
          value,
          label: column.categories[value] ?? `${value}`,
        }))}
        selected={chosen}
        onselect={choose}
      />
    {:else}
      <RangeFilter
        {column}
        {filter}
        {choices}
        onchange={(changed) => view.setFilter(column.key, changed)}
      />
    {/if}
    {#if column.key !== INDEX}
      <div class="border-t p-2.5">
        <MultiSelect
          label="Choices depend on the filters of"
          options={possible.map(({ key, title }) => ({ value: key, label: title }))}
          selected={entryOf(dependencies, column.key) ?? []}
          onchange={(keys) => (app.settings.table.filterDependencies[column.key] = keys)}
        />
      </div>
    {/if}
    <div class="border-t p-1">
      <Button
        variant="ghost"
        class="w-full justify-start"
        disabled={!active}
        onclick={() => {
          view.setFilter(column.key, undefined);
          close();
        }}
      >
        <FilterXIcon /> Remove filter
      </Button>
    </div>
  {/snippet}
</PopoverButton>
