import ChatFormActionReasoning from '#lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionReasoning.svelte';
import { MessageRole, ReasoningEffort, ServerRole } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { chatStore, conversationsStore, serverStore } from '#lib/stores/index.ts';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

describe('Thinking toggle', () => {
	beforeEach(() => {
		serverStore.role = ServerRole.MODEL;
		conversationsStore.activeConversation = null;
		conversationsStore.preferences.pendingReasoningEffort = ReasoningEffort.DEFAULT;
	});

	it('disables thinking for the next request and restores the server default', async () => {
		const screen = render(ChatFormActionReasoning);
		const toggle = screen.getByRole('button', { name: 'Thinking' });

		await expect.element(toggle).toHaveAttribute('aria-pressed', 'true');
		await toggle.click();
		await expect.element(toggle).toHaveAttribute('aria-pressed', 'false');
		expect(chatStore.getApiOptions().enableThinking).toBe(false);

		const fetchMock = vi
			.spyOn(globalThis, 'fetch')
			.mockResolvedValueOnce(
				new Response(JSON.stringify({ choices: [{ message: { content: 'ok' } }] }))
			);
		await ChatService.sendMessage([{ content: 'Hallo', role: MessageRole.USER }], {
			...chatStore.getApiOptions(),
			stream: false
		});
		const request = JSON.parse(String(fetchMock.mock.lastCall?.[1]?.body));
		expect(request.chat_template_kwargs.enable_thinking).toBe(false);

		await toggle.click();
		await expect.element(toggle).toHaveAttribute('aria-pressed', 'true');
		expect(chatStore.getApiOptions().enableThinking).toBeUndefined();
		expect(conversationsStore.preferences.getReasoningEffort()).toBe(ReasoningEffort.DEFAULT);
	});

	it('stores the choice in the active conversation', async () => {
		const conversation = await DatabaseService.createConversation('Thinking test');
		conversationsStore.activeConversation = conversation;
		const screen = render(ChatFormActionReasoning);

		await screen.getByRole('button', { name: 'Thinking' }).click();
		await expect
			.poll(async () => (await DatabaseService.getConversation(conversation.id))?.reasoningEffort)
			.toBe(ReasoningEffort.OFF);
		await DatabaseService.deleteConversation(conversation.id);
	});
});
