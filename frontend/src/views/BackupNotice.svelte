<!-- Offer to restore edits that were not saved in another session. -->
<script lang="ts">
  import ArchiveRestoreIcon from "@lucide/svelte/icons/archive-restore";
  import * as Alert from "$lib/components/ui/alert";
  import { Button } from "$lib/components/ui/button";
  import type { App } from "$lib/app.svelte.ts";

  let { app }: { app: App } = $props();
  const time = $derived(app.backups[app.tableName ?? ""] ?? null);
  const formatted = $derived(
    time && new Date(time).toLocaleString("en", { dateStyle: "medium", timeStyle: "short" }),
  );
</script>

{#if time}
  <Alert.Root class="pr-44">
    <ArchiveRestoreIcon />
    <Alert.Title>Unsaved edits from {formatted}</Alert.Title>
    <Alert.Description>They were not saved to a file in an earlier session.</Alert.Description>
    <Alert.Action class="top-1/2 flex -translate-y-1/2 gap-2">
      <Button variant="ghost" size="sm" onclick={() => void app.discardBackup(time)}>
        Discard
      </Button>
      <Button size="sm" onclick={() => void app.restoreBackup(time)}>Restore</Button>
    </Alert.Action>
  </Alert.Root>
{/if}
