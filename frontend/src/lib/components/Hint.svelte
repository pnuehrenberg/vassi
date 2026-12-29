<!--
  Tooltip of an element. Escape and clicks close the menu or dialog that is open, and only without
  one the tooltip.
-->
<script lang="ts">
  import type { Snippet } from "svelte";
  import * as Tooltip from "$lib/components/ui/tooltip";

  interface Props {
    /** The element. It needs the attributes in the argument. */
    target?: Snippet<[attributes: Record<string, unknown>]>;
    /** In place of `target`, an element whose tooltip is visible as long as this component exists. */
    anchor?: HTMLElement;
    children: Snippet;
  }
  let { target, anchor, children }: Props = $props();
</script>

<Tooltip.Root open={anchor !== undefined}>
  {#if target}
    <Tooltip.Trigger>
      {#snippet child({ props })}{@render target(props)}{/snippet}
    </Tooltip.Trigger>
  {/if}
  <Tooltip.Content
    customAnchor={anchor ?? null}
    escapeKeydownBehavior="defer-otherwise-close"
    interactOutsideBehavior="defer-otherwise-close"
  >
    {@render children()}
  </Tooltip.Content>
</Tooltip.Root>
