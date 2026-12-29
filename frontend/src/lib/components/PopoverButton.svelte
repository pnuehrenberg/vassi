<!-- Icon button that opens a popover. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  import type { ButtonProps } from "$lib/components/ui/button";
  import * as Popover from "$lib/components/ui/popover";
  import IconButton from "./IconButton.svelte";

  interface Props extends Pick<ButtonProps, "class" | "size"> {
    label: string;
    icon: Snippet;
    contentClass?: string;
    pressed?: boolean;
    /** The argument closes the popover. */
    children: Snippet<[close: () => void]>;
  }
  let {
    label,
    icon,
    contentClass,
    pressed,
    children,
    class: className,
    size = "icon",
  }: Props = $props();
  let open = $state(false);
</script>

<Popover.Root bind:open>
  <Popover.Trigger>
    {#snippet child({ props })}
      <IconButton
        {label}
        {size}
        {...pressed === undefined ? {} : { pressed }}
        {...props}
        class={className}
      >
        {@render icon()}
      </IconButton>
    {/snippet}
  </Popover.Trigger>
  <Popover.Content align="end" class={contentClass}>
    {@render children(() => (open = false))}
  </Popover.Content>
</Popover.Root>
