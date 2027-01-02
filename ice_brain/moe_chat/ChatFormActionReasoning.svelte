<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Lightbulb, LightbulbOff } from '@lucide/svelte';
	import { ReasoningEffort } from '#lib/enums/index.ts';
	import { useReasoningMenu } from '#lib/hooks/use-reasoning-menu.svelte.ts';
	import ChatFormActionReasoningMenu from './ChatFormActionReasoningMenu.svelte';

	const reasoning = useReasoningMenu();

	function toggleThinking(): void {
		reasoning.select(
			reasoning.isOff
				? { label: 'Default', value: ReasoningEffort.DEFAULT }
				: { label: 'Off', value: ReasoningEffort.OFF }
		);
	}
</script>

<Button
	aria-label="Thinking"
	aria-pressed={!reasoning.isOff}
	class="h-8 gap-1 px-2 text-caption"
	onclick={toggleThinking}
	title="Thinking für die nächste Antwort ein- oder ausschalten"
	type="button"
	variant="ghost"
>
	{#if reasoning.isOff}
		<LightbulbOff class="size-3.5" />
		Thinking: Aus
	{:else}
		<Lightbulb class="size-3.5" />
		Thinking: An
	{/if}
</Button>
<ChatFormActionReasoningMenu />
