import type { LanguageModelV4Prompt } from '@ai-sdk/provider';

import { APICallError } from '@ai-sdk/provider';
import { convertReadableStreamToArray } from '@ai-sdk/provider-utils/test';
import { generateText, streamText, tool } from 'ai';
import { describe, expect, it } from 'vitest';
import { z } from 'zod/v4';
import { convertToMelaraChatMessages } from './chat/convert-to-melara-chat-messages';
import locales from './locales/en.json';
import { createMelara } from './provider';
import {
  buildMelaraSessionConfig,
  parseMelaraRealtimeServerEvent,
  serializeMelaraRealtimeClientEvent,
} from './realtime/melara-realtime-event-mapper';
import { melaraRealtimeURL } from './realtime/melara-realtime-model';
import { MelaraAPIError } from './schemas/error-response';
import {
  createMockChatTransport,
  createMockLanguageModel,
  createMockMelara,
  melaraErrorPresets,
} from './testing';
import { deterministicStringify } from './utils/deterministic-stringify';

const PROMPT: LanguageModelV4Prompt = [
  { role: 'user', content: [{ type: 'text', text: 'Hello' }] },
];

function sseResponse(chunks: string[]): Response {
  return new Response(chunks.join(''), {
    status: 200,
    headers: { 'content-type': 'text/event-stream' },
  });
}

describe('@melara/ai-sdk-provider Wave 1 and Wave 2 hardening', () => {
  it('handles missing toolCallDelta.index and omitted type on first streamed tool call', async () => {
    const fetch: typeof globalThis.fetch = async () =>
      sseResponse([
        'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Checking..."},"finish_reason":null}]}\n\n',
        'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_1","function":{"name":"lookup","arguments":"{\\"q\\":"}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"\\"ok\\"}"}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"  "}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        'data: [DONE]\n\n',
      ]);

    const provider = createMelara({ apiKey: 'test-key', fetch });
    const { stream } = await provider.chat('m').doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);

    const types = parts.map((p) => p.type);
    const textEndIdx = types.indexOf('text-end');
    const toolStartIdx = types.indexOf('tool-input-start');
    const toolEndIdx = types.indexOf('tool-input-end');
    const toolCallIdx = types.indexOf('tool-call');
    expect(textEndIdx).toBeGreaterThan(-1);
    expect(textEndIdx).toBeLessThan(toolStartIdx);
    expect(toolEndIdx).toBeLessThan(toolCallIdx);

    const deltasAfterCall = parts
      .slice(toolCallIdx + 1)
      .filter((p) => p.type === 'tool-input-delta');
    expect(deltasAfterCall).toEqual([]);

    const calls = parts.filter((p) => p.type === 'tool-call');
    expect(calls).toHaveLength(1);
    expect(calls[0]).toMatchObject({
      toolCallId: 'call_1',
      toolName: 'lookup',
      input: '{"q":"ok"}',
    });
  });

  it('closes unclosed tool-input-start in flush when finish_reason is length', async () => {
    const fetch: typeof globalThis.fetch = async () =>
      sseResponse([
        'data: {"id":"c2","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_cut","type":"function","function":{"name":"big","arguments":"{\\"a\\":"}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"c2","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1"}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"c2","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n',
        'data: [DONE]\n\n',
      ]);

    const provider = createMelara({ apiKey: 'test-key', fetch });
    const { stream } = await provider.chat('m').doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);

    expect(parts.filter((p) => p.type === 'tool-input-start')).toHaveLength(1);
    expect(parts.filter((p) => p.type === 'tool-input-end')).toHaveLength(1);
    expect(parts.filter((p) => p.type === 'tool-call')).toHaveLength(0);
  });

  it('skips providerExecuted tool calls in convertToMelaraChatMessages and localizes execution-denied', () => {
    const converted = convertToMelaraChatMessages([
      {
        role: 'assistant',
        content: [
          {
            type: 'tool-call',
            toolCallId: 'srv_1',
            toolName: 'web_search',
            input: { q: 'melara' },
            providerExecuted: true,
          },
          {
            type: 'tool-call',
            toolCallId: 'cli_1',
            toolName: 'get_time',
            input: undefined,
          },
          { type: 'text', text: 'Done.' },
        ],
      },
      {
        role: 'tool',
        content: [
          {
            type: 'tool-result',
            toolCallId: 'cli_1',
            toolName: 'get_time',
            output: { type: 'execution-denied' },
          },
        ],
      },
    ]);

    expect(converted[0]).toMatchObject({
      role: 'assistant',
      content: 'Done.',
      tool_calls: [
        {
          id: 'cli_1',
          type: 'function',
          function: { name: 'get_time', arguments: '{}' },
        },
      ],
    });
    expect(converted[1]).toMatchObject({
      role: 'tool',
      tool_call_id: 'cli_1',
      content: locales.errors.toolExecutionDenied,
    });
    expect(deterministicStringify(undefined)).toBe('{}');
  });

  it('preserves HTTP(S) image URLs as type url in doGenerate and doStream', async () => {
    const generateFetch: typeof globalThis.fetch = async () =>
      Response.json({
        id: 'img-gen',
        model: 'm',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: 'Here is your image.',
              images: [
                {
                  type: 'image_url',
                  image_url: { url: 'https://cdn.example.com/pic.png?v=1' },
                },
                {
                  type: 'image_url',
                  image_url: { url: 'data:image/webp;base64,UklGRg==' },
                },
              ],
            },
            finish_reason: 'stop',
          },
        ],
      });

    const genResult = await createMelara({
      apiKey: 'test-key',
      fetch: generateFetch,
    })
      .chat('m')
      .doGenerate({ prompt: PROMPT });

    const files = genResult.content.filter((p) => p.type === 'file');
    expect(files).toEqual([
      {
        type: 'file',
        mediaType: 'image/png',
        data: {
          type: 'url',
          url: new URL('https://cdn.example.com/pic.png?v=1'),
        },
      },
      {
        type: 'file',
        mediaType: 'image/webp',
        data: { type: 'data', data: 'UklGRg==' },
      },
    ]);

    const streamFetch: typeof globalThis.fetch = async () =>
      sseResponse([
        'data: {"id":"img-s","model":"m","choices":[{"index":0,"delta":{"images":[{"type":"image_url","image_url":{"url":"https://cdn.example.com/a.avif"}}]},"finish_reason":"stop"}]}\n\n',
        'data: [DONE]\n\n',
      ]);

    const { stream } = await createMelara({
      apiKey: 'test-key',
      fetch: streamFetch,
    })
      .chat('m')
      .doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);
    expect(parts.find((p) => p.type === 'file')).toEqual({
      type: 'file',
      mediaType: 'image/avif',
      data: { type: 'url', url: new URL('https://cdn.example.com/a.avif') },
    });
  });

  it('emits source-document for file annotations and unique source IDs for duplicate url citations', async () => {
    const fetch: typeof globalThis.fetch = async () =>
      Response.json({
        id: 'src-1',
        model: 'm',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: 'Cited text.',
              annotations: [
                {
                  type: 'url_citation',
                  url_citation: { url: 'https://example.com', title: 'First' },
                },
                {
                  type: 'url_citation',
                  url_citation: { url: 'https://example.com', title: 'Second' },
                },
                {
                  type: 'file',
                  file: { hash: 'h1', name: 'report.pdf' },
                },
              ],
            },
            finish_reason: 'stop',
          },
        ],
      });

    const result = await createMelara({ apiKey: 'test-key', fetch })
      .chat('m')
      .doGenerate({ prompt: PROMPT });

    const sources = result.content.filter((p) => p.type === 'source');
    expect(sources).toHaveLength(3);
    expect(sources[0]?.id).not.toBe(sources[1]?.id);
    expect(sources[2]).toMatchObject({
      type: 'source',
      sourceType: 'document',
      mediaType: 'application/pdf',
      title: 'report.pdf',
      filename: 'report.pdf',
    });
  });

  it('defaults createMelara compatibility to strict, strips undefined headers, handles choices-less chunks and sticky stream error', async () => {
    let seenHeaders: Headers | undefined;
    let seenBody: Record<string, unknown> | undefined;
    const fetch: typeof globalThis.fetch = async (_url, init) => {
      seenHeaders = new Headers(init?.headers);
      seenBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return sseResponse([
        'data: {"id":"dbg-1","debug":{"echo_upstream_body":true}}\n\n',
        'data: {"id":"dbg-1","usage":{"prompt_tokens":5,"prompt_tokens_details":{"cached_tokens":null},"completion_tokens":3,"completion_tokens_details":{},"total_tokens":null}}\n\n',
        'data: {"error":{"code":"no_credits","message":"empty"}}\n\n',
        'data: {"id":"dbg-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        'data: [DONE]\n\n',
      ]);
    };

    const provider = createMelara({
      apiKey: 'test-key',
      headers: { 'X-Keep': 'yes', 'X-Drop': undefined },
      fetch,
    });
    const { stream } = await provider.chat('m').doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);

    expect(seenHeaders?.get('x-keep')).toBe('yes');
    expect(seenHeaders?.has('x-drop')).toBe(false);
    expect(seenBody?.stream_options).toEqual({ include_usage: true });
    const finish = parts.find((p) => p.type === 'finish');
    expect(finish?.finishReason.unified).toBe('error');
  });

  it('validates provider tools, normalizes audio MIME params, and rejects audio URLs in tool results', async () => {
    let capturedBody: Record<string, unknown> | undefined;
    const fetch: typeof globalThis.fetch = async (_url, init) => {
      capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return Response.json({
        id: 't1',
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

    const model = createMelara({ apiKey: 'test-key', fetch }).chat('m');
    await model.doGenerate({
      prompt: PROMPT,
      providerOptions: { melara: { stream: true } },
      tools: [
        {
          type: 'provider',
          id: 'melara.web_search',
          name: 'web_search',
          args: { searchFilter: { maxResults: 3 } },
        },
      ],
    });
    expect(capturedBody?.stream).toBe(false);
    expect(capturedBody?.tools).toEqual([
      {
        type: 'melara:web_search',
        parameters: {
          search_filter: { max_results: 3 },
        },
      },
    ]);

    await expect(
      model.doGenerate({
        prompt: PROMPT,
        tools: [
          {
            type: 'provider',
            id: 'invalid_tool_id' as `${string}.${string}`,
            name: 'invalid',
            args: {},
          },
        ],
      }),
    ).rejects.toThrow('Invalid provider tool ID');

    const audioPrompt: LanguageModelV4Prompt = [
      {
        role: 'user',
        content: [
          {
            type: 'file',
            mediaType: 'AUDIO/MPEG; codecs=mp3',
            data: { type: 'data', data: 'QUJD' },
          },
        ],
      },
    ];
    const converted = convertToMelaraChatMessages(audioPrompt);
    expect(converted[0]).toEqual({
      role: 'user',
      content: [
        { type: 'input_audio', input_audio: { data: 'QUJD', format: 'mp3' } },
      ],
    });

    expect(() =>
      convertToMelaraChatMessages([
        {
          role: 'tool',
          content: [
            {
              type: 'tool-result',
              toolCallId: 'c1',
              toolName: 'audio_tool',
              output: {
                type: 'content',
                value: [
                  {
                    type: 'file',
                    mediaType: 'audio/wav',
                    data: {
                      type: 'url',
                      url: new URL('https://example.com/a.wav'),
                    },
                  },
                ],
              },
            },
          ],
        },
      ]),
    ).toThrow(locales.errors.audioUrl);
  });

  it('hardens realtime network retry wrapping, abortSignal forwarding, event_id, null parsing, and ws URL', async () => {
    expect(melaraRealtimeURL('ws://localhost:4000/v1', 'rt-1')).toBe(
      'ws://localhost:4000/v1/realtime?model=rt-1',
    );
    expect(parseMelaraRealtimeServerEvent(null)).toEqual({
      type: 'custom',
      rawType: 'unknown',
      raw: null,
    });
    expect(
      serializeMelaraRealtimeClientEvent(
        {
          type: 'response-cancel',
          eventId: 'evt_9',
        } as Parameters<typeof serializeMelaraRealtimeClientEvent>[0],
        'rt-1',
      ),
    ).toEqual({ type: 'response.cancel', event_id: 'evt_9' });
    expect(
      buildMelaraSessionConfig(
        { providerOptions: { melara: { temperature: 0.4 } } },
        'rt-1',
      ),
    ).toMatchObject({ temperature: 0.4 });

    let receivedSignal: AbortSignal | undefined;
    const err = new TypeError('fetch failed');
    Object.assign(err, { cause: { code: 'ECONNREFUSED' } });
    const provider = createMelara({
      apiKey: 'test-key',
      fetch: async (_input, init) => {
        receivedSignal = init?.signal ?? undefined;
        throw err;
      },
    });
    const ac = new AbortController();
    try {
      await provider.experimental_realtime.getToken({
        model: 'rt-1',
        abortSignal: ac.signal,
      } as Parameters<typeof provider.experimental_realtime.getToken>[0]);
      expect.fail('expected error');
    } catch (caught) {
      expect(APICallError.isInstance(caught)).toBe(true);
      expect((caught as APICallError).isRetryable).toBe(true);
      expect(receivedSignal).toBe(ac.signal);
    }
  });

  it('hardens embeddings (HTTP 200 error + index sorting) and transcription (reserved form fields + extensions)', async () => {
    const errEmbed = createMelara({
      apiKey: 'test-key',
      fetch: async () =>
        Response.json({ error: { code: 'no_credits', message: 'nope' } }),
    });
    await expect(
      errEmbed.embeddingModel('emb').doEmbed({ values: ['hi'] }),
    ).rejects.toBeInstanceOf(MelaraAPIError);

    const sortedEmbed = createMelara({
      apiKey: 'test-key',
      fetch: async () =>
        Response.json({
          object: 'list',
          model: 'emb',
          data: [
            { object: 'embedding', index: 1, embedding: [2] },
            { object: 'embedding', index: 0, embedding: [1] },
          ],
        }),
    });
    const embedded = await sortedEmbed
      .embeddingModel('emb')
      .doEmbed({ values: ['a', 'b'] });
    expect(embedded.embeddings).toEqual([[1], [2]]);

    let capturedForm: FormData | undefined;
    const sttProvider = createMelara({
      apiKey: 'test-key',
      fetch: async (_url, init) => {
        capturedForm = init?.body as FormData;
        return Response.json({ text: 'hello' });
      },
    });
    await sttProvider
      .transcriptionModel('whisper-1', {
        extraBody: { model: 'hijack', file: 'hijack', language: 'en' },
      })
      .doGenerate({
        audio: new Uint8Array([1, 2, 3]),
        mediaType: 'video/mp4',
      });
    expect(capturedForm?.getAll('model')).toEqual(['whisper-1']);
    expect(capturedForm?.getAll('file')).toHaveLength(1);
    const uploadedFile = capturedForm?.get('file') as File;
    expect(uploadedFile.name).toBe('audio.mp4');
  });
});

describe('MelaraResponsesLanguageModel (/v1/responses)', () => {
  it('supports generateText with store:false, structured text.format, citations, and MCP approval requests', async () => {
    const bodies: Array<Record<string, unknown>> = [];
    const fetch: typeof globalThis.fetch = async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      return Response.json({
        id: 'resp_1',
        model: 'openai/gpt-5',
        status: 'completed',
        output: [
          {
            type: 'reasoning',
            id: 'rs_1',
            summary: [{ type: 'summary_text', text: 'Planning answer' }],
            encrypted_content: 'enc_blob',
          },
          {
            type: 'message',
            id: 'msg_1',
            role: 'assistant',
            content: [
              {
                type: 'output_text',
                text: 'Result ready.',
                annotations: [
                  {
                    type: 'url_citation',
                    url: 'https://docs.example.com',
                    title: 'Docs',
                  },
                  {
                    type: 'file_citation',
                    file_id: 'file_7',
                    filename: 'spec.pdf',
                  },
                ],
              },
            ],
          },
          {
            type: 'mcp_approval_request',
            id: 'apr_1',
            name: 'delete_record',
            arguments: '{"id":42}',
          },
        ],
        usage: {
          input_tokens: 12,
          output_tokens: 8,
          total_tokens: 20,
          input_tokens_details: { cached_tokens: 2 },
          output_tokens_details: { reasoning_tokens: 3 },
          cost: 0.001,
        },
      });
    };

    const provider = createMelara({ apiKey: 'test-key', fetch });
    const model = provider.responses('openai/gpt-5', {
      provider: { zdr: true },
    });

    const result = await model.doGenerate({
      prompt: [
        { role: 'user', content: [{ type: 'text', text: 'Check docs' }] },
        {
          role: 'tool',
          content: [
            {
              type: 'tool-approval-response',
              approvalId: 'apr_prev',
              approved: true,
              reason: 'User confirmed',
            },
          ],
        },
      ],
      responseFormat: {
        type: 'json',
        name: 'answer',
        schema: { type: 'object', properties: { ok: { type: 'boolean' } } },
      },
    });

    expect(bodies[0]?.store).toBe(false);
    expect(bodies[0]?.provider).toEqual({ zdr: true });
    expect(bodies[0]?.text).toMatchObject({
      format: { type: 'json_schema', name: 'answer', strict: true },
    });
    expect(bodies[0]?.input).toContainEqual({
      type: 'mcp_approval_response',
      approval_request_id: 'apr_prev',
      approve: true,
      reason: 'User confirmed',
    });

    expect(result.content).toContainEqual(
      expect.objectContaining({ type: 'reasoning', text: 'Planning answer' }),
    );
    expect(result.content).toContainEqual(
      expect.objectContaining({ type: 'text', text: 'Result ready.' }),
    );
    expect(result.content).toContainEqual(
      expect.objectContaining({
        type: 'source',
        sourceType: 'url',
        url: 'https://docs.example.com',
      }),
    );
    expect(result.content).toContainEqual(
      expect.objectContaining({
        type: 'source',
        sourceType: 'document',
        filename: 'spec.pdf',
      }),
    );
    expect(result.content).toContainEqual({
      type: 'tool-approval-request',
      approvalId: 'apr_1',
      toolCallId: 'apr_1',
    });
    expect(result.usage.inputTokens.cacheRead).toBe(2);
    expect(result.usage.outputTokens.reasoning).toBe(3);
  });

  it('streams interleaved reasoning, text, document citations, and function calls through AI SDK streamText', async () => {
    const fetch: typeof globalThis.fetch = async () =>
      sseResponse([
        'data: {"type":"response.created","response":{"id":"resp_s1","model":"openai/gpt-5","status":"in_progress","output":[]}}\n\n',
        'data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1"}}\n\n',
        'data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1","delta":"Step 1"}\n\n',
        'data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1"}}\n\n',
        'data: {"type":"response.output_text.delta","item_id":"msg_1","delta":"Calling tool"}\n\n',
        'data: {"type":"response.output_text.annotation.added","annotation":{"type":"file_citation","file_id":"f1","filename":"guide.md"}}\n\n',
        'data: {"type":"response.output_text.done","item_id":"msg_1"}\n\n',
        'data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_99","name":"lookup","arguments":""}}\n\n',
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\\"city\\":\\"NYC\\"}"}\n\n',
        'data: {"type":"response.function_call_arguments.done","item_id":"fc_1","arguments":"{\\"city\\":\\"NYC\\"}"}\n\n',
        'data: {"type":"response.completed","response":{"id":"resp_s1","model":"openai/gpt-5","status":"completed","output":[],"usage":{"input_tokens":15,"output_tokens":9,"total_tokens":24}}}\n\n',
      ]);

    const provider = createMelara({ apiKey: 'test-key', fetch });
    const result = streamText({
      model: provider.responses('openai/gpt-5'),
      prompt: 'Look up NYC',
      tools: {
        lookup: tool({
          description: 'Lookup city',
          inputSchema: z.object({ city: z.string() }),
        }),
      },
      maxRetries: 0,
    });

    const parts = [];
    for await (const part of result.fullStream) {
      parts.push(part);
    }

    expect(parts.some((p) => p.type === 'reasoning-delta')).toBe(true);
    expect(parts.some((p) => p.type === 'text-delta')).toBe(true);
    expect(
      parts.some((p) => p.type === 'source' && p.sourceType === 'document'),
    ).toBe(true);
    expect(parts).toContainEqual(
      expect.objectContaining({
        type: 'tool-call',
        toolCallId: 'call_99',
        toolName: 'lookup',
        input: { city: 'NYC' },
      }),
    );
  });
});

describe('@melara/ai-sdk-provider/testing', () => {
  it('runs deterministic offline generateText, streamText, errors, and ChatTransport', async () => {
    const mock = createMockMelara({
      turns: [
        {
          reasoning: 'Thinking offline',
          textChunks: ['Hello ', 'offline'],
          sources: [
            {
              sourceType: 'document',
              mediaType: 'application/pdf',
              title: 'Handbook',
              filename: 'handbook.pdf',
            },
          ],
          usage: { inputTokens: 10, outputTokens: 5, cost: 0.0002 },
          zdr: true,
        },
        { error: melaraErrorPresets.noCredits() },
      ],
    });

    const gen = await generateText({
      model: mock.responses('melara/test'),
      prompt: 'Ping',
      maxRetries: 0,
    });
    expect(gen.text).toBe('Hello offline');
    expect(gen.reasoningText).toBe('Thinking offline');
    expect(gen.sources).toHaveLength(1);
    expect(mock.calls).toHaveLength(1);

    await expect(
      generateText({
        model: mock('melara/test'),
        prompt: 'Second',
        maxRetries: 0,
      }),
    ).rejects.toMatchObject({ name: 'MelaraAPIError', code: 'no_credits' });

    const single = createMockLanguageModel({
      turns: [{ error: melaraErrorPresets.guardrailBlocked('pii-filter') }],
    });
    await expect(
      generateText({ model: single, prompt: 'Test', maxRetries: 0 }),
    ).rejects.toMatchObject({
      name: 'MelaraAPIError',
      code: 'guardrail_blocked',
    });

    const transport = createMockChatTransport({
      steps: [
        {
          text: 'Ask the user',
          toolCalls: [
            {
              toolCallId: 'q_1',
              toolName: 'askQuestions',
              input: { questions: [{ id: 'env', prompt: 'Target env?' }] },
              requiresApproval: true,
              approvalId: 'apr_q1',
            },
          ],
        },
      ],
    });
    const stream = await transport.sendMessages({
      trigger: 'submit-message',
      chatId: 'chat_1',
      messageId: undefined,
      messages: [],
      abortSignal: undefined,
    });
    const chunks = await convertReadableStreamToArray(stream);
    expect(chunks.map((c) => c.type)).toContain('tool-input-available');
    expect(chunks.map((c) => c.type)).toContain('tool-approval-request');
    expect(transport.requests).toHaveLength(1);
  });

  it('preserves calls and unique IDs across createMockMelara multi-turn runs, maps guardrail_blocked 403, parses nested SSE error frames, and cancels delayed mock streams cleanly', async () => {
    const guardrailErr = melaraErrorPresets.guardrailBlocked('pii-filter');
    expect(guardrailErr.statusCode).toBe(403);
    expect(guardrailErr.code).toBe('guardrail_blocked');
    expect(guardrailErr.message).toBe(
      'This request was blocked by a guardrail.',
    );

    const mock = createMockMelara({
      turns: [
        {
          toolCalls: [{ toolName: 'lookup', input: { q: 'a' } }],
        },
        {
          toolCalls: [{ toolName: 'lookup', input: { q: 'b' } }],
        },
        { text: 'Done' },
      ],
    });
    const model = mock('melara/test');
    const step1 = await model.doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: '1' }] }],
    });
    const step2 = await model.doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: '2' }] }],
    });
    const step3 = await model.doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: '3' }] }],
    });

    expect(model.calls).toHaveLength(3);
    expect(mock.calls).toHaveLength(3);
    const id1 = step1.content.find((p) => p.type === 'tool-call')?.toolCallId;
    const id2 = step2.content.find((p) => p.type === 'tool-call')?.toolCallId;
    expect(id1).toBeTruthy();
    expect(id2).toBeTruthy();
    expect(id1).not.toBe(id2);
    expect(step1.response?.id).not.toBe(step2.response?.id);
    expect(step3.content).toContainEqual(
      expect.objectContaining({ type: 'text', text: 'Done' }),
    );

    const sseFetch: typeof globalThis.fetch = async () =>
      sseResponse([
        `data: ${JSON.stringify({
          type: 'error',
          error: {
            code: 'guardrail_blocked',
            message: 'Blocked by policy',
          },
        })}\n\n`,
        'data: [DONE]\n\n',
      ]);
    const provider = createMelara({ apiKey: 'test-key', fetch: sseFetch });
    const streamRes = await provider.responses('melara/test').doStream({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    });
    const parts = await convertReadableStreamToArray(streamRes.stream);
    const errPart = parts.find((p) => p.type === 'error');
    expect(errPart).toBeDefined();
    expect(errPart?.error).toMatchObject({
      name: 'MelaraAPIError',
      code: 'guardrail_blocked',
      message: 'This request was blocked by a guardrail.',
    });

    const delayed = createMockLanguageModel({
      turns: [{ textChunks: ['a', 'b', 'c'], chunkDelayMs: 10 }],
    });
    const { stream: delayedStream } = await delayed.doStream({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'cancel' }] }],
    });
    const reader = delayedStream.getReader();
    await reader.read();
    await reader.cancel();
    await new Promise((resolve) => setTimeout(resolve, 40));

    const delayedTransport = createMockChatTransport({
      steps: [{ textChunks: ['x', 'y', 'z'], chunkDelayMs: 10 }],
    });
    const uiStream = await delayedTransport.sendMessages({
      trigger: 'submit-message',
      chatId: 'chat_cancel',
      messageId: undefined,
      messages: [],
      abortSignal: undefined,
    });
    const uiReader = uiStream.getReader();
    await uiReader.read();
    await uiReader.cancel();
    await new Promise((resolve) => setTimeout(resolve, 40));
  });
});
