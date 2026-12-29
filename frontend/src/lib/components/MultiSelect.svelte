<!-- Field to choose several options. They are shown as chips that can be removed. -->
<script lang="ts" generics="Value extends string | number">
  import ChevronDownIcon from "@lucide/svelte/icons/chevron-down";
  import XIcon from "@lucide/svelte/icons/x";
  import { Badge } from "$lib/components/ui/badge";
  import * as Field from "$lib/components/ui/field";
  import * as InputGroup from "$lib/components/ui/input-group";
  import * as Popover from "$lib/components/ui/popover";
  import OptionList, { toggled } from "./OptionList.svelte";
  import type { Option } from "./Select.svelte";

  interface Props {
    label: string;
    options: Option<Value>[];
    selected: Value[];
    onchange: (selected: Value[]) => void;
  }
  let { label, options, selected, onchange }: Props = $props();
  const id = $props.id();
  let open = $state(false);
  let field = $state<HTMLDivElement | null>(null);
  const chosen = $derived(options.filter(({ value }) => selected.includes(value)));
</script>

<Field.Field>
  <Field.Label for={id}>{label}</Field.Label>
  <Popover.Root bind:open>
    <InputGroup.Root
      bind:ref={field}
      class="h-auto min-h-8"
      onclick={(event) => {
        if (!(event.target as Element).closest("button")) open = true;
      }}
    >
      <div class="flex flex-1 flex-wrap gap-1 px-1 py-[5px]">
        {#each chosen as option (option.value)}
          <Badge variant="secondary" class="pr-0.5">
            {option.label}
            <button
              type="button"
              class="text-muted-foreground hover:text-foreground focus-visible:ring-ring/50 rounded-full p-0.5 outline-none focus-visible:ring-2"
              aria-label="Remove {option.label}"
              onclick={() => onchange(toggled(selected, option.value))}
            >
              <XIcon class="size-3" />
            </button>
          </Badge>
        {:else}
          <span class="text-muted-foreground px-1.5 leading-5">None</span>
        {/each}
      </div>
      <InputGroup.Addon align="inline-end" class="py-0">
        <Popover.Trigger>
          {#snippet child({ props })}
            <InputGroup.Button {...props} {id} size="icon-xs">
              <ChevronDownIcon />
            </InputGroup.Button>
          {/snippet}
        </Popover.Trigger>
      </InputGroup.Addon>
    </InputGroup.Root>
    <Popover.Content class="w-(--bits-popover-anchor-width) p-0" customAnchor={field}>
      <OptionList
        {label}
        {options}
        {selected}
        onselect={(value) => onchange(toggled(selected, value))}
      />
    </Popover.Content>
  </Popover.Root>
</Field.Field>
