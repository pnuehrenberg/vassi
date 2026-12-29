<!--
  Button with an icon, and its name and key as a tooltip. With `pressed`, it can be on or off. With
  `obstacle`, it cannot be used, and the tooltip tells the reason. A disabled button keeps the focus,
  which the keys of the video need.
-->
<script lang="ts">
  import { mergeProps } from "bits-ui";
  import type { Component, Snippet } from "svelte";
  import { Button, type ButtonProps } from "$lib/components/ui/button";
  import * as Kbd from "$lib/components/ui/kbd";
  import Hint from "./Hint.svelte";

  type Props = ButtonProps & {
    label: string;
    pressed?: boolean;
    /** Name or icon of the key that does the same. */
    key?: string | Component;
    obstacle?: string | undefined;
    children: Snippet;
  };
  let {
    label,
    pressed,
    key: Key,
    obstacle,
    disabled = false,
    onclick,
    class: className,
    children,
    ...props
  }: Props = $props();
  const usable = $derived(!disabled && obstacle === undefined);
</script>

<Hint>
  {#snippet target(attributes)}
    <Button
      variant="ghost"
      size="icon"
      aria-label={label}
      aria-pressed={pressed}
      aria-disabled={!usable}
      class={[
        pressed && "bg-muted text-highlight hover:text-highlight aria-expanded:text-highlight",
        "aria-disabled:pointer-events-auto aria-disabled:opacity-50",
        className,
      ]}
      {...mergeProps(attributes, props, { onclick: usable ? onclick : undefined })}
    >
      {@render children()}
    </Button>
  {/snippet}
  {obstacle ?? label}
  {#if Key && obstacle === undefined}
    <Kbd.Root>
      {#if typeof Key === "string"}{Key}{:else}<Key />{/if}
    </Kbd.Root>
  {/if}
</Hint>
