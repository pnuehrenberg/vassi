<!-- List of options with a search field. -->
<script lang="ts" module>
  /** The selection after a click on an option. */
  export const toggled = <Value,>(selected: Value[], value: Value): Value[] =>
    selected.includes(value) ? selected.filter((other) => other !== value) : [...selected, value];
</script>

<script lang="ts" generics="Value extends string | number">
  import Trash2Icon from "@lucide/svelte/icons/trash-2";
  import { untrack } from "svelte";
  import * as Command from "$lib/components/ui/command";
  import { findMatches } from "$lib/search.ts";
  import IconButton from "./IconButton.svelte";
  import SearchList from "./SearchList.svelte";
  import type { Option } from "./Select.svelte";

  interface Props {
    label: string;
    options: Option<Value>[];
    selected: Value[];
    onselect: (value: Value) => void;
    /** Options with a button to remove them, in the place of the check mark. */
    unused?: Value[];
    onremove?: (value: Value) => void;
  }
  let { label, options, selected, onselect, unused = [], onremove }: Props = $props();
  let search = $state("");
  /** The list opens at the first selected option. */
  const current = untrack(() => `${selected[0] ?? ""}`);
</script>

<SearchList {label} {current} bind:search>
  {#each findMatches(options, search, ({ label }) => label) as option (option.value)}
    <Command.Item
      value={`${option.value}`}
      data-checked={selected.includes(option.value)}
      onSelect={() => onselect(option.value)}
    >
      {option.label === "" ? "(empty)" : option.label}
      {#if unused.includes(option.value)}
        <!-- The click and the keys belong to the button. The item would choose the option. -->
        <IconButton
          label="Remove the unused value"
          size="icon-xs"
          class="text-muted-foreground absolute right-1"
          onclick={(event) => {
            event.stopPropagation();
            onremove?.(option.value);
          }}
          onkeydown={(event) => {
            if (event.key === "Enter" || event.key === " ") event.stopPropagation();
          }}
        >
          <Trash2Icon />
        </IconButton>
      {/if}
    </Command.Item>
  {/each}
</SearchList>
