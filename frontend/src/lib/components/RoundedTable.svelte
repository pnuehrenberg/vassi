<!--
  Table with space at both sides. Its rounded frame also cuts the corners of the first and the last
  row, where the background of a row does not end at a line. A table that is larger than its frame
  can be scrolled. The attributes `data-hidden-left` and `data-hidden-right` of the frame tell at
  which sides a part of it is hidden.
-->
<script lang="ts">
  import type { Snippet } from "svelte";
  import * as Table from "$lib/components/ui/table";

  interface Props {
    class?: string;
    /** Height of the frame in pixels. */
    height?: number;
    children: Snippet;
  }
  let { class: className, height = $bindable(0), children }: Props = $props();
  let table = $state<HTMLTableElement | null>(null);
  let hidden = $state.raw({ left: false, right: false });

  $effect(() => {
    const container = table?.parentElement;
    if (!table || !container) return;
    const update = () => {
      const { scrollLeft, scrollWidth, clientWidth } = container;
      // The largest position can be a fraction of a pixel smaller than the difference.
      hidden = { left: scrollLeft > 0, right: scrollLeft < scrollWidth - clientWidth - 1 };
    };
    const observer = new ResizeObserver(update);
    observer.observe(container);
    observer.observe(table);
    container.addEventListener("scroll", update, { passive: true });
    return () => {
      observer.disconnect();
      container.removeEventListener("scroll", update);
    };
  });
</script>

<div
  class={[
    "flex flex-col overflow-hidden rounded-lg *:data-[slot=table-container]:min-h-0",
    className,
  ]}
  bind:clientHeight={height}
  data-hidden-left={hidden.left || undefined}
  data-hidden-right={hidden.right || undefined}
>
  <!-- With separate borders, the fixed header and the fixed last column keep their lines. -->
  <Table.Root
    bind:ref={table}
    class="border-separate border-spacing-0 [&_tr>*]:border-b [&_tbody>tr:last-child>*]:border-b-0 [&_tr>:first-child]:pl-4 [&_tr>:last-child]:pr-4"
  >
    {@render children()}
  </Table.Root>
</div>
