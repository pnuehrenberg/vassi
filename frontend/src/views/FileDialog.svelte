<!-- Choice of a file or folder on the computer on which the server runs. -->
<script lang="ts">
  import CornerLeftUpIcon from "@lucide/svelte/icons/corner-left-up";
  import FileIcon from "@lucide/svelte/icons/file";
  import FolderIcon from "@lucide/svelte/icons/folder";
  import { untrack } from "svelte";
  import { Button } from "$lib/components/ui/button";
  import * as Command from "$lib/components/ui/command";
  import * as Dialog from "$lib/components/ui/dialog";
  import * as Field from "$lib/components/ui/field";
  import { Input } from "$lib/components/ui/input";
  import type { Folder } from "$lib/api.ts";
  import type { App } from "$lib/app.svelte.ts";
  import { findMatches } from "$lib/search.ts";
  import ErrorAlert from "$lib/components/ErrorAlert.svelte";
  import SearchList from "$lib/components/SearchList.svelte";

  interface Props {
    app: App;
    open: boolean;
    title: string;
    /** Endings of the files that are shown. Without them, a folder is chosen. */
    suffixes?: string[];
    /** Name of the file to save. Without it, an existing file is chosen. */
    saveAs?: string;
    /** Explanation below the name of the file to save. */
    note?: string;
    /** The dialog closes if the result is true. */
    onselect: (path: string) => Promise<boolean>;
  }
  let { app, open = $bindable(), title, suffixes = [], saveAs, note, onselect }: Props = $props();
  const id = $props.id();
  let folder = $state.raw<Folder | null>(null);
  let path = $state("");
  let name = $state("");
  let content = $state<HTMLElement | null>(null);
  let search = $state("");
  let busy = $state(false);
  let requests = 0;
  /** Number of the request whose answer the list shows. */
  let answered = 0;

  /** The list belongs to the folder in the path field. */
  const listed = $derived(folder?.path === path);
  const isShown = (file: string) => suffixes.some((end) => file.toLowerCase().endsWith(end));
  /** The path field contains an existing file to open. */
  const isFile = $derived(saveAs === undefined && isShown(path));
  const entries = $derived(
    (folder?.entries ?? []).filter((entry) => entry.folder || isShown(entry.name)),
  );
  /** The list does not tell whether such a file exists, and would be overwritten. */
  const unlisted = $derived(/^\.|[/\\]/.test(name.trim()));
  const exists = $derived(entries.some((entry) => !entry.folder && entry.name === name.trim()));

  async function show(next: string) {
    const request = ++requests;
    const before = { path, search };
    const loaded = await app.attempt(() => app.api.folder(next));
    if (!loaded || request < answered) return;
    answered = request;
    // What the user has typed in the meantime stays.
    if (path === before.path || listed) path = loaded.result.path;
    if (search === before.search) search = "";
    folder = loaded.result;
    app.folder = folder.path;
  }

  async function choose(chosen: string) {
    busy = true;
    if (await onselect(chosen)) open = false;
    busy = false;
  }

  $effect(() => {
    if (!open) return;
    untrack(() => {
      name = saveAs ?? "";
      path = app.folder;
      search = "";
      void show(path);
    });
  });
</script>

<Dialog.Root bind:open>
  <Dialog.Content
    class="sm:max-w-xl"
    bind:ref={content}
    onOpenAutoFocus={(event) => {
      event.preventDefault();
      const field = saveAs === undefined ? "[data-slot=command-input]" : `[id="${id}-name"]`;
      content?.querySelector<HTMLInputElement>(field)?.focus();
    }}
  >
    <Dialog.Header><Dialog.Title>{title}</Dialog.Title></Dialog.Header>
    <ErrorAlert message={app.error} onclose={() => (app.error = null)} />
    <form
      class="flex gap-2"
      onsubmit={(event) => {
        event.preventDefault();
        if (isFile) void choose(path);
        else void show(path);
      }}
    >
      <Button
        variant="outline"
        size="icon"
        aria-label="Parent folder"
        onclick={() => folder && void show(folder.parent)}
      >
        <CornerLeftUpIcon />
      </Button>
      <Input
        aria-label="Path"
        spellcheck={false}
        bind:value={path}
        onchange={() => !isFile && void show(path)}
      />
    </form>
    <SearchList
      label="Files"
      placeholder="Search in this folder"
      empty="Nothing to choose from here"
      class="border"
      listClass="h-72 max-h-none"
      bind:search
    >
      {#each findMatches(entries, search, (entry) => entry.name) as entry (entry.path)}
        <Command.Item
          value={entry.name}
          disabled={busy}
          onSelect={() => {
            if (entry.folder) void show(entry.path);
            else if (saveAs === undefined) void choose(entry.path);
            else name = entry.name;
          }}
        >
          {#if entry.folder}<FolderIcon />{:else}<FileIcon />{/if}
          {entry.name}
        </Command.Item>
      {/each}
    </SearchList>
    {#if saveAs !== undefined}
      <form
        class="flex items-start gap-2"
        onsubmit={(event) => {
          event.preventDefault();
          void choose(`${path}/${name.trim()}`);
        }}
      >
        <Field.Field>
          <Field.Label for="{id}-name">File name</Field.Label>
          <Input id="{id}-name" spellcheck={false} bind:value={name} />
          {#if unlisted}
            <Field.Error>The name cannot start with a dot or contain a slash.</Field.Error>
          {:else if note}
            <Field.Description>{note}</Field.Description>
          {/if}
        </Field.Field>
        <!-- At the height of the input, below the space of its label. -->
        <Button
          type="submit"
          class="mt-7"
          variant={exists ? "destructive" : "default"}
          disabled={busy || !listed || unlisted || name.trim() === ""}
        >
          {exists ? "Overwrite" : "Save"}
        </Button>
      </form>
    {:else if suffixes.length === 0}
      <Dialog.Footer>
        <Button disabled={busy || !listed} onclick={() => void choose(path)}>
          Use this folder
        </Button>
      </Dialog.Footer>
    {/if}
  </Dialog.Content>
</Dialog.Root>
