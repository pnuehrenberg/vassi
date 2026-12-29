<!-- Choice of the tracks, the tables of observations and the videos of each group. -->
<script lang="ts">
  import FolderSearchIcon from "@lucide/svelte/icons/folder-search";
  import PlusIcon from "@lucide/svelte/icons/plus";
  import XIcon from "@lucide/svelte/icons/x";
  import * as AlertDialog from "$lib/components/ui/alert-dialog";
  import { Button } from "$lib/components/ui/button";
  import * as Dialog from "$lib/components/ui/dialog";
  import * as Table from "$lib/components/ui/table";
  import type { App } from "$lib/app.svelte.ts";
  import ErrorAlert from "$lib/components/ErrorAlert.svelte";
  import FilePath, { fileName } from "$lib/components/FilePath.svelte";
  import IconButton from "$lib/components/IconButton.svelte";
  import RoundedTable from "$lib/components/RoundedTable.svelte";
  import FileDialog from "./FileDialog.svelte";

  let { app, open = $bindable() }: { app: App; open: boolean } = $props();

  interface Request {
    title: string;
    suffixes?: string[];
    saveAs?: string;
    onselect: (path: string) => Promise<boolean>;
  }
  let request = $state.raw<Request | null>(null);
  let choosing = $state(false);

  const project = $derived(app.state!.project);
  const groups = $derived(app.state!.groups.map(({ id }) => `${id}`));
  const withoutFile = $derived(
    Object.keys(app.state!.tables).filter((name) => !(name in project.observations)),
  );
  const found = $derived(groups.filter((group) => project.videos[group]).length);

  function choose(next: Request) {
    request = next;
    choosing = true;
  }

  /** Let the user choose a project file. */
  export function openProject() {
    choose({
      title: "Open a project",
      suffixes: [".json"],
      onselect: (path) => app.load(path),
    });
  }

  const setVideos = (group: string, files: string[]) => app.open({ videos: { [group]: files } });

  async function matchVideos(folder: string): Promise<boolean> {
    const matches = await app.attempt(() => app.api.matchVideos(folder));
    if (!matches) return false;
    if (Object.keys(matches.result).length === 0) {
      app.error = "No video in this folder has the name of a group.";
      return false;
    }
    return app.open({ videos: matches.result });
  }
</script>

<Dialog.Root bind:open>
  <Dialog.Content class="flex max-h-[90vh] flex-col sm:max-w-2xl">
    <Dialog.Header>
      <Dialog.Title>Files</Dialog.Title>
      {#if groups.length > 0}
        <Dialog.Description>{found} of {groups.length} groups have a video.</Dialog.Description>
      {/if}
    </Dialog.Header>
    {#if !choosing}<ErrorAlert message={app.error} onclose={() => (app.error = null)} />{/if}

    <!-- Only the list is scrolled. The buttons below it stay visible. -->
    <RoundedTable class="min-h-0">
      <Table.Body>
        <Table.Row>
          <Table.Head>Tracks</Table.Head>
          <Table.Cell class="whitespace-normal wrap-anywhere">
            {#if project.tracks}<FilePath path={project.tracks} />{:else}
              <span class="text-muted-foreground">An Arrow file that vassi wrote</span>
            {/if}
          </Table.Cell>
          <Table.Cell class="text-right">
            <IconButton
              label="Choose the tracks"
              onclick={() =>
                choose({
                  title: "Choose the tracks",
                  suffixes: [".arrow"],
                  onselect: (tracks) => app.open({ tracks }),
                })}
            >
              <FolderSearchIcon />
            </IconButton>
          </Table.Cell>
        </Table.Row>

        <Table.Row>
          <Table.Head>Observations</Table.Head>
          <Table.Cell class="text-muted-foreground">CSV or Arrow files</Table.Cell>
          <Table.Cell class="text-right">
            <IconButton
              label="Add observations"
              onclick={() =>
                choose({
                  title: "Add observations",
                  suffixes: [".csv", ".arrow"],
                  onselect: (path) => app.open({ added: [path] }),
                })}
            >
              <PlusIcon />
            </IconButton>
          </Table.Cell>
        </Table.Row>
        {#each withoutFile as name (name)}
          <Table.Row>
            <Table.Cell></Table.Cell>
            <Table.Cell>
              {name} <span class="text-muted-foreground">(without a file)</span>
            </Table.Cell>
            <Table.Cell></Table.Cell>
          </Table.Row>
        {/each}
        {#each Object.entries(project.observations) as [name, path] (name)}
          <Table.Row>
            <Table.Cell></Table.Cell>
            <Table.Cell class="whitespace-normal wrap-anywhere">
              {name} <span class="text-muted-foreground"><FilePath {path} /></span>
            </Table.Cell>
            <Table.Cell class="text-right">
              <IconButton label="Remove {name}" onclick={() => void app.open({ removed: [name] })}>
                <XIcon />
              </IconButton>
            </Table.Cell>
          </Table.Row>
        {/each}

        <Table.Row>
          <Table.Head>Videos</Table.Head>
          <Table.Cell class="text-muted-foreground">Files with the names of the groups</Table.Cell>
          <Table.Cell class="text-right">
            <IconButton
              label="Choose the folder of the videos"
              disabled={groups.length === 0}
              onclick={() =>
                choose({ title: "Choose the folder of the videos", onselect: matchVideos })}
            >
              <FolderSearchIcon />
            </IconButton>
          </Table.Cell>
        </Table.Row>
        {#each groups as group (group)}
          {const files = $derived(project.videos[group] ?? [])}
          <Table.Row>
            <Table.Cell class="align-top whitespace-normal wrap-anywhere">
              <!-- As high as a button, so that it is level with the first file. -->
              <div class="flex min-h-8 items-center">{group}</div>
            </Table.Cell>
            <Table.Cell class="whitespace-normal wrap-anywhere">
              {#each files as file, index (index)}
                <div class="flex min-h-8 items-center gap-1">
                  <FilePath path={file} />
                  <IconButton
                    label="Remove {fileName(file)}"
                    size="icon-xs"
                    onclick={() => void setVideos(group, files.toSpliced(index, 1))}
                  >
                    <XIcon />
                  </IconButton>
                </div>
              {:else}
                <span class="text-muted-foreground">No video</span>
              {/each}
            </Table.Cell>
            <Table.Cell class="text-right align-top">
              <IconButton
                label={files.length > 0
                  ? `Add the next part to ${group}`
                  : `Add a video to ${group}`}
                onclick={() =>
                  choose({
                    title: `Video of ${group}`,
                    suffixes: app.state!.video_suffixes,
                    onselect: (path) => setVideos(group, [...files, path]),
                  })}
              >
                <PlusIcon />
              </IconButton>
            </Table.Cell>
          </Table.Row>
        {/each}
      </Table.Body>
    </RoundedTable>

    <Dialog.Footer>
      <Button variant="outline" onclick={openProject}>Open a project</Button>
      <Button
        variant="outline"
        onclick={() =>
          choose({
            title: "Save the project",
            suffixes: [".json"],
            saveAs: "project.json",
            onselect: async (path) => {
              const saved = await app.attempt(async () => {
                await app.saveSettings();
                await app.api.saveProject(path);
              });
              return saved !== null;
            },
          })}
      >
        Save the project
      </Button>
      <Button onclick={() => (open = false)}>Done</Button>
    </Dialog.Footer>
  </Dialog.Content>
</Dialog.Root>

{#if request}
  <FileDialog {app} bind:open={choosing} {...request} />
{/if}

<!-- It is created last, so that it is shown in front of the file dialog. -->
{#if app.question}
  <AlertDialog.Root bind:open={() => true, (shown) => !shown && app.question?.answer(false)}>
    <AlertDialog.Content>
      <AlertDialog.Header>
        <AlertDialog.Title>Discard edits?</AlertDialog.Title>
        <AlertDialog.Description>
          These tables have edits that are not saved to a file: {app.question.tables.join(", ")}.
        </AlertDialog.Description>
      </AlertDialog.Header>
      <AlertDialog.Footer>
        <AlertDialog.Cancel>Cancel</AlertDialog.Cancel>
        <AlertDialog.Action variant="destructive" onclick={() => app.question?.answer(true)}>
          Discard
        </AlertDialog.Action>
      </AlertDialog.Footer>
    </AlertDialog.Content>
  </AlertDialog.Root>
{/if}
