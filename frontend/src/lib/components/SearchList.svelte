<!-- List with a search field as its header. The items are given for the text in the field. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  import * as Command from "$lib/components/ui/command";

  interface Props {
    label: string;
    search: string;
    placeholder?: string;
    /** Text in place of an empty list. */
    empty?: string;
    /** Value of the item that is marked at first. */
    current?: string;
    class?: string;
    listClass?: string;
    children: Snippet;
  }
  let {
    label,
    search = $bindable(),
    placeholder = "Search",
    empty = "No results",
    current = "",
    class: className,
    listClass,
    children,
  }: Props = $props();
</script>

<Command.Root
  {label}
  value={current}
  shouldFilter={false}
  class={[
    "p-0 **:data-[slot=command-input-wrapper]:border-b **:data-[slot=command-input-wrapper]:p-0 **:data-[slot=input-group]:border-0 **:data-[slot=input-group]:bg-transparent! **:data-[slot=input-group]:ring-0!",
    className,
  ]}
>
  <Command.Input {placeholder} bind:value={search} />
  <Command.List class={["p-1", listClass]}>
    {@render children()}
    <Command.Empty>{empty}</Command.Empty>
  </Command.List>
</Command.Root>
