<!-- Name of a file, with the whole path as a tooltip. -->
<script lang="ts" module>
  export const fileName = (path: string) => path.slice(path.lastIndexOf("/") + 1);
  /** Name of a file without its ending. */
  export const fileStem = (path: string) => fileName(path).replace(/\.[^.]*$/, "");
</script>

<script lang="ts">
  import Hint from "./Hint.svelte";

  let { path }: { path: string } = $props();
</script>

<Hint>
  {#snippet target(attributes)}
    <button
      type="button"
      {...attributes}
      class="focus-visible:ring-ring/50 cursor-default rounded-sm text-left wrap-anywhere outline-none focus-visible:ring-3"
    >
      {fileName(path)}
    </button>
  {/snippet}
  <span class="wrap-anywhere">{path}</span>
</Hint>
