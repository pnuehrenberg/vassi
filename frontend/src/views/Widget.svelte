<script lang="ts">
  import { BitsConfig } from "bits-ui";
  import FolderOpenIcon from "@lucide/svelte/icons/folder-open";
  import { onDestroy, onMount } from "svelte";
  import { Button } from "$lib/components/ui/button";
  import * as Empty from "$lib/components/ui/empty";
  import * as Tooltip from "$lib/components/ui/tooltip";
  import type { App } from "$lib/app.svelte.ts";
  import { errorText } from "$lib/app.svelte.ts";
  import ErrorAlert from "$lib/components/ErrorAlert.svelte";
  import { Theme } from "$lib/theme.svelte.ts";
  import BackupNotice from "./BackupNotice.svelte";
  import FilesDialog from "./FilesDialog.svelte";
  import ObservationTable from "./ObservationTable.svelte";
  import Toolbar from "./Toolbar.svelte";
  import VideoDialog from "./VideoDialog.svelte";

  let { app }: { app: App } = $props();
  const theme = new Theme();
  const SAVE_DELAY = 500;

  let root = $state.raw<HTMLElement | null>(null);
  let layer = $state.raw<HTMLElement | null>(null);
  let fullscreen = $state(false);
  let showFiles = $state(false);
  let files = $state<FilesDialog>();
  /** The observation in the video dialog. Its row only belongs to one table. */
  let opened = $state.raw<{ row: number; table: string | undefined } | null>(null);
  const open = (row: number) => (opened = { row, table: app.tableId });

  onMount(() => void app.start());

  // Dialogs and menus are children of a popover. It is shown above everything else on the page, and
  // the cells of a notebook do not cut it off. A fullscreen element would cover the popover.
  $effect(() => {
    void fullscreen;
    layer?.showPopover();
    return () => layer?.hidePopover();
  });

  const saveSettings = (leaving: boolean) =>
    void app.saveSettings(leaving).catch((error: unknown) => (app.error = errorText(error)));
  onDestroy(() => saveSettings(true));
  $effect(() => {
    if (!app.changedSettings()) return;
    const timer = setTimeout(() => saveSettings(false), SAVE_DELAY);
    return () => clearTimeout(timer);
  });
</script>

<svelte:window onpagehide={() => saveSettings(true)} />
<svelte:document onfullscreenchange={() => (fullscreen = root?.matches(":fullscreen") ?? false)} />

<div
  bind:this={root}
  class={[
    "bg-background text-foreground flex flex-col gap-2 p-2 font-sans text-sm",
    { dark: theme.dark, "overflow-auto p-4": fullscreen },
  ]}
>
  {#if layer}
    <BitsConfig defaultPortalTo={layer}>
      <Tooltip.Provider disableHoverableContent ignoreNonKeyboardFocus>
        {#if !showFiles}
          <ErrorAlert message={app.error} onclose={() => (app.error = null)} />
        {/if}
        {#if app.state && app.tableName !== null}
          <Toolbar
            {app}
            {fullscreen}
            onfiles={() => (showFiles = true)}
            onfullscreen={() =>
              void (fullscreen ? document.exitFullscreen() : root?.requestFullscreen())}
          />
          <BackupNotice {app} />
          <ObservationTable {app} {fullscreen} onplay={open} />
        {:else if app.state}
          <Empty.Root>
            <Empty.Header>
              <Empty.Title>No observations</Empty.Title>
              <Empty.Description>
                Choose the tracks, observations and videos to get started.
              </Empty.Description>
            </Empty.Header>
            <Empty.Content>
              <div class="flex gap-2">
                <Button onclick={() => (showFiles = true)}><FolderOpenIcon /> Open files</Button>
                <Button variant="outline" onclick={() => files?.openProject()}>
                  Open a project
                </Button>
              </div>
            </Empty.Content>
          </Empty.Root>
        {/if}
        {#if app.state}
          <FilesDialog bind:this={files} {app} bind:open={showFiles} />
        {/if}
        {#if opened && opened.table === app.tableId}
          <VideoDialog {app} row={opened.row} onmove={open} onclose={() => (opened = null)} />
        {/if}
      </Tooltip.Provider>
    </BitsConfig>
  {/if}
  <div
    bind:this={layer}
    popover="manual"
    class="text-foreground fixed inset-0 m-0 size-0 overflow-visible border-0 bg-transparent p-0"
  ></div>
</div>
