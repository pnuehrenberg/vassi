<script lang="ts">
  import CircleAlertIcon from "@lucide/svelte/icons/circle-alert";
  import XIcon from "@lucide/svelte/icons/x";
  import * as Alert from "$lib/components/ui/alert";
  import { Button } from "$lib/components/ui/button";

  let { message, onclose }: { message: string | null; onclose: () => void } = $props();
</script>

{#if message !== null}
  <Alert.Root variant="destructive">
    <CircleAlertIcon />
    <Alert.Description class="wrap-anywhere">{message}</Alert.Description>
    <Alert.Action>
      <Button variant="ghost" size="icon-xs" aria-label="Hide" onclick={onclose}><XIcon /></Button>
    </Alert.Action>
  </Alert.Root>
{/if}
