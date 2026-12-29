<!-- Choice of the table, its columns and units, and the files. -->
<script lang="ts">
  import Columns3CogIcon from "@lucide/svelte/icons/columns-3-cog";
  import FolderOpenIcon from "@lucide/svelte/icons/folder-open";
  import MaximizeIcon from "@lucide/svelte/icons/maximize";
  import MinimizeIcon from "@lucide/svelte/icons/minimize";
  import PlusIcon from "@lucide/svelte/icons/plus";
  import SaveIcon from "@lucide/svelte/icons/save";
  import { Badge } from "$lib/components/ui/badge";
  import { Button } from "$lib/components/ui/button";
  import * as Field from "$lib/components/ui/field";
  import { Input } from "$lib/components/ui/input";
  import type { App } from "$lib/app.svelte.ts";
  import CheckboxField from "$lib/components/CheckboxField.svelte";
  import { fileName, fileStem } from "$lib/components/FilePath.svelte";
  import IconButton from "$lib/components/IconButton.svelte";
  import PopoverButton from "$lib/components/PopoverButton.svelte";
  import Select from "$lib/components/Select.svelte";
  import SelectField from "$lib/components/SelectField.svelte";
  import SwitchField from "$lib/components/SwitchField.svelte";
  import FileDialog from "./FileDialog.svelte";

  interface Props {
    app: App;
    fullscreen: boolean;
    onfiles: () => void;
    onfullscreen: () => void;
  }
  let { app, fullscreen, onfiles, onfullscreen }: Props = $props();
  const id = $props.id();
  let newName = $state("");
  let newKind = $state<"text" | "checkbox">("text");
  let columnError = $state<string | null>(null);
  let saving = $state(false);
  const settings = $derived(app.settings.table);
  const name = $derived(app.tableName ?? "");
  /** The opened file contains times. The saved one contains timestamps, and gets another name. */
  const converted = $derived(app.state?.tables[name]?.converted ?? false);
  const proposed = $derived.by(() => {
    const file = fileName(app.state?.project.observations[name] ?? `${name}.csv`);
    const stem = fileStem(file);
    return converted ? `${stem}_timestamps${file.slice(stem.length)}` : file;
  });

  function showColumn(key: string, shown: boolean) {
    const hidden = settings.hiddenColumns.filter((other) => other !== key);
    settings.hiddenColumns = shown ? hidden : [...hidden, key];
    // The table does not show the filter of a hidden column.
    if (!shown) app.view.setFilter(key, undefined);
  }
</script>

{#snippet changes()}
  <IconButton label="Save the table to a file" onclick={() => (saving = true)}>
    <SaveIcon />
  </IconButton>
  <PopoverButton label="Add a column">
    {#snippet icon()}<PlusIcon />{/snippet}
    {#snippet children(close)}
      <form
        onsubmit={async (event) => {
          event.preventDefault();
          columnError = await app.addColumn(newName.trim(), newKind);
          if (columnError !== null) return;
          newName = "";
          close();
        }}
      >
        <Field.Group>
          <Field.Field>
            <Field.Label for="{id}-name">Name</Field.Label>
            <Input id="{id}-name" bind:value={newName} />
            {#if columnError}<Field.Error>{columnError}</Field.Error>{/if}
          </Field.Field>
          <SelectField
            label="Content"
            bind:value={newKind}
            options={[
              { value: "text", label: "Text" },
              { value: "checkbox", label: "Checkbox" },
            ]}
          />
          <Button type="submit" disabled={newName.trim() === ""}>Add</Button>
        </Field.Group>
      </form>
    {/snippet}
  </PopoverButton>
{/snippet}

<div class="flex items-center gap-1">
  <Select
    aria-label="Table"
    value={app.tableName ?? ""}
    options={Object.keys(app.state?.tables ?? {}).map((name) => ({ value: name, label: name }))}
    onchange={(name) => void app.selectTable(name)}
  />
  <span class="flex-1"></span>

  <!-- At the start of the buttons, the badge does not move any of them. -->
  {#if app.edited[app.tableName ?? ""]}<Badge variant="outline">Not saved</Badge>{/if}
  {#if !app.readOnly}{@render changes()}{/if}

  <PopoverButton label="Table settings">
    {#snippet icon()}<Columns3CogIcon />{/snippet}
    {#snippet children()}
      <Field.Group>
        <SelectField
          label="Time unit"
          bind:value={() => settings.timeUnit, (unit) => app.setTimeUnit(unit)}
          options={[
            { value: "frames", label: "Timestamps" },
            { value: "seconds", label: "Seconds" },
            { value: "time", label: "hh:mm:ss.mmm" },
          ]}
        />
        {#if !app.readOnly}
          <SwitchField label="Allow deleting rows" bind:checked={settings.allowDeleting} />
        {/if}
        <Field.Set>
          <Field.Legend variant="label">Shown columns</Field.Legend>
          <Field.Group class="max-h-64 gap-3 overflow-auto p-1">
            {#each app.columns as { key, title } (key)}
              <CheckboxField
                label={title}
                bind:checked={
                  () => !settings.hiddenColumns.includes(key), (shown) => showColumn(key, shown)
                }
              />
            {/each}
          </Field.Group>
        </Field.Set>
      </Field.Group>
    {/snippet}
  </PopoverButton>

  {#if !app.readOnly}
    <IconButton label="Files" onclick={onfiles}><FolderOpenIcon /></IconButton>
  {/if}
  <IconButton label={fullscreen ? "Leave fullscreen mode" : "Fullscreen"} onclick={onfullscreen}>
    {#if fullscreen}<MinimizeIcon />{:else}<MaximizeIcon />{/if}
  </IconButton>
</div>

<FileDialog
  {app}
  bind:open={saving}
  title="Save the table"
  suffixes={[".csv", ".arrow"]}
  saveAs={proposed}
  note={converted ? "The times were converted: start and stop are saved as timestamps." : undefined}
  onselect={(path) => app.saveTable(path)}
/>
