import type { LanguageModelV4Prompt } from '@ai-sdk/provider';

import { describe, expect, it } from 'vitest';
import { createMelara } from './provider';
import {
  MELARA_SERVER_TOOL_NAMES,
  melaraServerTool,
  melaraServerTools,
} from './types/melara-server-tools';

const PROMPT: LanguageModelV4Prompt = [
  { role: 'user', content: [{ type: 'text', text: 'hello' }] },
];

function jsonResponse(body: unknown) {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
}

function makeChatFetch(capture: { body?: Record<string, unknown> }) {
  return async (_url: RequestInfo | URL, init?: RequestInit) => {
    capture.body = JSON.parse(String(init?.body ?? '{}'));
    return jsonResponse({
      id: 'chat-1',
      model: 'm',
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: 'ok' },
          finish_reason: 'stop',
        },
      ],
    });
  };
}

function makeResponsesFetch(capture: { body?: Record<string, unknown> }) {
  return async (_url: RequestInfo | URL, init?: RequestInit) => {
    capture.body = JSON.parse(String(init?.body ?? '{}'));
    return jsonResponse({
      id: 'resp-1',
      object: 'response',
      status: 'completed',
      model: 'm',
      output: [
        {
          type: 'message',
          id: 'msg-1',
          role: 'assistant',
          status: 'completed',
          content: [{ type: 'output_text', text: 'ok' }],
        },
      ],
    });
  };
}

describe('Melara server tools in @melara/ai-sdk-provider', () => {
  it('exposes all 12 shipped server tools', () => {
    expect(MELARA_SERVER_TOOL_NAMES).toEqual([
      'web_search',
      'web_fetch',
      'advisor',
      'subagent',
      'fusion',
      'apply_patch',
      'files',
      'image_generation',
      'datetime',
      'docs_search',
      'tool_search',
      'search_models',
    ]);
    expect(melaraServerTools.webSearch({ maxUses: 3 }).id).toBe(
      'melara.web_search',
    );
    expect(melaraServerTools.docsSearch().id).toBe('melara.docs_search');
    expect(melaraServerTools.searchModels({ maxResults: 5 }).id).toBe(
      'melara.search_models',
    );
  });

  it('nests server tool args under parameters in chat completions', async () => {
    const capture: { body?: Record<string, unknown> } = {};
    const model = createMelara({
      apiKey: 'test-key',
      fetch: makeChatFetch(capture),
    }).chat('m');

    await model.doGenerate({
      prompt: PROMPT,
      tools: [
        melaraServerTools.webSearch({
          maxUses: 3,
          allowedDomains: ['example.com'],
        }),
        melaraServerTools.docsSearch(),
        {
          type: 'provider',
          id: 'melara.web_fetch',
          name: 'web_fetch',
          args: { parameters: { maxContentTokens: 2048 } },
        },
      ],
    });

    expect(capture.body?.tools).toEqual([
      {
        type: 'melara:web_search',
        parameters: {
          max_uses: 3,
          allowed_domains: ['example.com'],
        },
      },
      {
        type: 'melara:docs_search',
      },
      {
        type: 'melara:web_fetch',
        parameters: {
          max_content_tokens: 2048,
        },
      },
    ]);
  });

  it('nests server tool args under parameters in responses API for all 12 tools', async () => {
    const capture: { body?: Record<string, unknown> } = {};
    const model = createMelara({
      apiKey: 'test-key',
      fetch: makeResponsesFetch(capture),
    }).responses('m');

    await model.doGenerate({
      prompt: PROMPT,
      tools: [
        melaraServerTools.webSearch({ maxUses: 2 }),
        melaraServerTools.webFetch({ maxUses: 5, maxContentTokens: 4000 }),
        melaraServerTools.advisor({
          model: 'openai/gpt-5',
          maxCompletionTokens: 512,
        }),
        melaraServerTools.subagent({
          model: 'openai/gpt-5-mini',
          maxToolCalls: 4,
        }),
        melaraServerTools.fusion({
          analysisModels: ['openai/gpt-5'],
          maxToolCalls: 2,
        }),
        melaraServerTools.applyPatch({ engine: 'melara' }),
        melaraServerTools.files(),
        melaraServerTools.imageGeneration({
          outputFormat: 'png',
          outputCompression: 90,
        }),
        melaraServerTools.datetime({ timezone: 'UTC' }),
        melaraServerTools.docsSearch(),
        melaraServerTools.toolSearch({ maxResults: 10, engine: 'melara' }),
        melaraServerTools.searchModels({ maxResults: 8 }),
      ],
    });

    expect(capture.body?.tools).toEqual([
      { type: 'melara:web_search', parameters: { max_uses: 2 } },
      {
        type: 'melara:web_fetch',
        parameters: { max_uses: 5, max_content_tokens: 4000 },
      },
      {
        type: 'melara:advisor',
        parameters: { model: 'openai/gpt-5', max_completion_tokens: 512 },
      },
      {
        type: 'melara:subagent',
        parameters: { model: 'openai/gpt-5-mini', max_tool_calls: 4 },
      },
      {
        type: 'melara:fusion',
        parameters: { analysis_models: ['openai/gpt-5'], max_tool_calls: 2 },
      },
      { type: 'melara:apply_patch', parameters: { engine: 'melara' } },
      { type: 'melara:files' },
      {
        type: 'melara:image_generation',
        parameters: { output_format: 'png', output_compression: 90 },
      },
      { type: 'melara:datetime', parameters: { timezone: 'UTC' } },
      { type: 'melara:docs_search' },
      {
        type: 'melara:tool_search',
        parameters: { max_results: 10, engine: 'melara' },
      },
      { type: 'melara:search_models', parameters: { max_results: 8 } },
    ]);
  });

  it('supports mixing client function tools with server tools', async () => {
    const capture: { body?: Record<string, unknown> } = {};
    const model = createMelara({
      apiKey: 'test-key',
      fetch: makeResponsesFetch(capture),
    }).responses('m');

    await model.doGenerate({
      prompt: PROMPT,
      tools: [
        {
          type: 'function',
          name: 'get_weather',
          description: 'Get weather',
          inputSchema: {
            type: 'object',
            properties: { city: { type: 'string' } },
            required: ['city'],
          },
        },
        melaraServerTool('datetime', { timezone: 'America/Denver' }),
      ],
    });

    expect(capture.body?.tools).toEqual([
      {
        type: 'function',
        name: 'get_weather',
        description: 'Get weather',
        parameters: {
          type: 'object',
          properties: { city: { type: 'string' } },
          required: ['city'],
        },
      },
      {
        type: 'melara:datetime',
        parameters: { timezone: 'America/Denver' },
      },
    ]);
  });
});
