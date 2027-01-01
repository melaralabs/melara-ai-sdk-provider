import type { LanguageModelV4Prompt } from '@ai-sdk/provider';

import { convertReadableStreamToArray } from '@ai-sdk/provider-utils/test';
import { describe, expect, it, vi } from 'vitest';
import { getBase64FromDataUrl } from './chat/file-url-utils';
import messages from './locales/en.json';
import { createMelara } from './provider';
import { MelaraAPIError } from './schemas/error-response';
import { ReasoningDetailType } from './schemas/reasoning-details';
import { mapMelaraFinishReason } from './utils/map-finish-reason';
import { mergeProviderRouting } from './utils/merge-provider-routing';
import { withStreamErrorHandling } from './utils/with-stream-error-handling';

const PROMPT: LanguageModelV4Prompt = [
  { role: 'user', content: [{ type: 'text', text: 'Hello' }] },
];

function sseResponse(chunks: string[]): Response {
  return new Response(chunks.join(''), {
    status: 200,
    headers: { 'content-type': 'text/event-stream' },
  });
}

describe('provider routing merge preserves ZDR and precedence', () => {
  it('merges sources in precedence order, ignores non-objects and undefined values, and clears on null', () => {
    expect(
      mergeProviderRouting(
        { zdr: true, data_collection: 'deny' },
        { sort: 'latency', max_price: { prompt: '2' } },
        { sort: 'price' },
        { require_parameters: true, zdr: undefined },
      ),
    ).toEqual({
      zdr: true,
      data_collection: 'deny',
      sort: 'price',
      max_price: { prompt: '2' },
      require_parameters: true,
    });

    expect(mergeProviderRouting({ zdr: true }, 'bad', 42, ['x'], true)).toEqual(
      { zdr: true },
    );

    expect(mergeProviderRouting({ zdr: true }, null)).toBeUndefined();
    expect(
      mergeProviderRouting({ zdr: true }, null, { sort: 'throughput' }),
    ).toEqual({ sort: 'throughput' });

    const polluted = mergeProviderRouting(
      { zdr: true },
      JSON.parse('{"__proto__":{"polluted":true},"sort":"price"}'),
    );
    expect(polluted).toEqual({ zdr: true, sort: 'price' });
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });

  it('preserves zdr across chat doGenerate and doStream', async () => {
    const bodies: Array<Record<string, unknown>> = [];
    const fetch: typeof globalThis.fetch = async (_url, init) => {
      const body = JSON.parse(String(init?.body ?? '{}')) as Record<
        string,
        unknown
      >;
      bodies.push(body);
      if (body.stream) {
        return sseResponse([
          'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
          'data: [DONE]\n\n',
        ]);
      }
      return Response.json({
        id: 'c1',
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

    const provider = createMelara({
      apiKey: 'test',
      fetch,
      extraBody: { provider: { require_parameters: true } },
    });
    const model = provider.chat('m', {
      provider: { zdr: true, data_collection: 'deny' },
      extraBody: { provider: { sort: 'latency' } },
    });

    await model.doGenerate({
      prompt: PROMPT,
      providerOptions: {
        melara: { provider: { max_price: { prompt: '1' } } },
      },
    });
    const streamResult = await model.doStream({
      prompt: PROMPT,
      providerOptions: {
        melara: { provider: { quantizations: ['fp16'] } },
      },
    });
    await convertReadableStreamToArray(streamResult.stream);
    await model.doGenerate({
      prompt: PROMPT,
      providerOptions: {
        melara: { provider: null },
      },
    });

    expect(bodies[0]?.provider).toEqual({
      zdr: true,
      require_parameters: true,
      data_collection: 'deny',
      sort: 'latency',
      max_price: { prompt: '1' },
    });
    expect(bodies[1]?.provider).toEqual({
      zdr: true,
      require_parameters: true,
      data_collection: 'deny',
      sort: 'latency',
      quantizations: ['fp16'],
    });
    expect('provider' in (bodies[2] ?? {})).toBe(false);
  });

  it('preserves zdr across responses, image, and embedding models', async () => {
    const bodies: Record<string, Record<string, unknown>> = {};
    const fetch: typeof globalThis.fetch = async (url, init) => {
      const target = String(url);
      const body = JSON.parse(String(init?.body ?? '{}')) as Record<
        string,
        unknown
      >;
      if (target.endsWith('/responses')) {
        bodies.responses = body;
        return Response.json({
          id: 'r1',
          model: 'm',
          status: 'completed',
          output: [],
        });
      }
      if (target.endsWith('/images/generations')) {
        bodies.image = body;
        return Response.json({ data: [{ b64_json: 'AAAA' }] });
      }
      bodies.embedding = body;
      return Response.json({
        object: 'list',
        model: 'm',
        data: [{ object: 'embedding', index: 0, embedding: [0.1, 0.2] }],
      });
    };

    const provider = createMelara({ apiKey: 'test', fetch });

    await provider
      .responses('m', {
        provider: { zdr: true, data_collection: 'deny' },
      })
      .doGenerate({
        prompt: PROMPT,
        providerOptions: { melara: { provider: { sort: 'price' } } },
      });

    await provider.imageModel('m', { provider: { zdr: true } }).doGenerate({
      prompt: 'draw',
      n: 1,
      size: undefined,
      aspectRatio: undefined,
      seed: undefined,
      files: undefined,
      mask: undefined,
      providerOptions: {
        melara: { provider: { max_price: { image: '0.1' } } },
      },
    });

    await provider
      .textEmbeddingModel('m', { provider: { zdr: true } })
      .doEmbed({
        values: ['hello'],
        providerOptions: { melara: { provider: { require_parameters: true } } },
      });

    expect(bodies.responses?.provider).toEqual({
      zdr: true,
      data_collection: 'deny',
      sort: 'price',
    });
    expect(bodies.image?.provider).toEqual({
      zdr: true,
      max_price: { image: '0.1' },
    });
    expect(bodies.embedding?.provider).toEqual({
      zdr: true,
      require_parameters: true,
    });
  });

  it('preserves verified_zdr and zdr: "verified" precedence across models', async () => {
    const bodies: Record<string, Record<string, unknown>> = {};
    const fetch: typeof globalThis.fetch = async (url, init) => {
      const target = String(url);
      const body = JSON.parse(String(init?.body ?? '{}')) as Record<
        string,
        unknown
      >;
      if (target.endsWith('/chat/completions')) {
        bodies.chat = body;
        return Response.json({
          id: 'c1',
          model: 'm',
          choices: [
            {
              index: 0,
              message: { role: 'assistant', content: 'ok' },
              finish_reason: 'stop',
            },
          ],
        });
      }
      if (target.endsWith('/responses')) {
        bodies.responses = body;
        return Response.json({
          id: 'r1',
          model: 'm',
          status: 'completed',
          output: [],
        });
      }
      if (target.endsWith('/images/generations')) {
        bodies.image = body;
        return Response.json({ data: [{ b64_json: 'AAAA' }] });
      }
      bodies.embedding = body;
      return Response.json({
        object: 'list',
        model: 'm',
        data: [{ object: 'embedding', index: 0, embedding: [0.1, 0.2] }],
      });
    };

    const provider = createMelara({
      apiKey: 'test',
      fetch,
      extraBody: { provider: { require_parameters: true } },
    });

    await provider
      .chat('m', {
        provider: { zdr: 'verified', data_collection: 'deny' },
        extraBody: { provider: { sort: 'latency' } },
      })
      .doGenerate({
        prompt: PROMPT,
        providerOptions: {
          melara: { provider: { verified_zdr: true, sort: 'price' } },
        },
      });

    await provider
      .responses('m', { provider: { verified_zdr: true } })
      .doGenerate({
        prompt: PROMPT,
        providerOptions: { melara: { provider: { zdr: 'verified' } } },
      });

    await provider
      .imageModel('m', { provider: { zdr: 'verified' } })
      .doGenerate({
        prompt: 'draw',
        n: 1,
        size: undefined,
        aspectRatio: undefined,
        seed: undefined,
        files: undefined,
        mask: undefined,
        providerOptions: { melara: { provider: { verified_zdr: true } } },
      });

    await provider
      .textEmbeddingModel('m', { provider: { verified_zdr: true } })
      .doEmbed({
        values: ['hello'],
        providerOptions: { melara: { provider: { zdr: 'verified' } } },
      });

    expect(bodies.chat?.provider).toEqual({
      zdr: 'verified',
      verified_zdr: true,
      data_collection: 'deny',
      require_parameters: true,
      sort: 'price',
    });
    expect(bodies.responses?.provider).toEqual({
      verified_zdr: true,
      require_parameters: true,
      zdr: 'verified',
    });
    expect(bodies.image?.provider).toEqual({
      zdr: 'verified',
      require_parameters: true,
      verified_zdr: true,
    });
    expect(bodies.embedding?.provider).toEqual({
      verified_zdr: true,
      require_parameters: true,
      zdr: 'verified',
    });
  });
});

describe('stream error handling, finish reasons, base64 extraction, and reasoning accumulation', () => {
  it('swallows reader.cancel rejections when downstream cancels an errored stream', async () => {
    const cancelSpy = vi.fn().mockRejectedValue(new Error('cancel failed'));
    const source = new ReadableStream<string>({
      pull(controller) {
        controller.enqueue('chunk');
      },
      cancel: cancelSpy,
    });

    const wrapped = withStreamErrorHandling(source, vi.fn());
    const reader = wrapped.getReader();
    await reader.read();
    await expect(reader.cancel('stop')).resolves.toBeUndefined();
    expect(cancelSpy).toHaveBeenCalledWith('stop');
  });

  it('extracts multi-MB base64 data URLs with newlines without regex matching the payload', () => {
    const payload = `${'ABCD'.repeat(500_000)}\n${'EFGH'.repeat(500_000)}`;
    expect(getBase64FromDataUrl(`DATA:IMAGE/PNG;BASE64,${payload}`)).toBe(
      payload,
    );
    expect(getBase64FromDataUrl('data:text/plain,hello')).toBe(
      'data:text/plain,hello',
    );
    expect(getBase64FromDataUrl('rawBase64')).toBe('rawBase64');
  });

  it('maps error finish reason to error', () => {
    expect(mapMelaraFinishReason('error')).toEqual({
      unified: 'error',
      raw: 'error',
    });
  });

  it('throws and emits MelaraAPIError on inline choice.error', async () => {
    const providerGen = createMelara({
      apiKey: 'test',
      fetch: async () =>
        Response.json({
          id: 'c1',
          model: 'm',
          choices: [
            {
              index: 0,
              message: { role: 'assistant', content: null },
              error: { code: 'rate_limit_exceeded', message: 'secret detail' },
            },
          ],
        }),
    });

    await expect(
      providerGen.chat('m').doGenerate({ prompt: PROMPT }),
    ).rejects.toMatchObject({
      name: 'MelaraAPIError',
      code: 'rate_limit_exceeded',
      message: messages.errors.rate_limit_exceeded,
    });

    const providerStream = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{},"error":{"code":"rate_limit_exceeded","message":"secret detail"}}]}\n\n',
          'data: [DONE]\n\n',
        ]),
    });
    const { stream } = await providerStream
      .chat('m')
      .doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);
    const errPart = parts.find((p) => p.type === 'error');
    const finishPart = parts.find((p) => p.type === 'finish');

    expect(errPart?.type).toBe('error');
    expect(errPart && errPart.type === 'error' && errPart.error).toBeInstanceOf(
      MelaraAPIError,
    );
    expect(
      finishPart && finishPart.type === 'finish' && finishPart.finishReason,
    ).toEqual({ unified: 'error', raw: undefined });
  });

  it('keeps separately signed reasoning.text blocks apart and avoids undefined keys', async () => {
    const provider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          `data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"${ReasoningDetailType.Text}","text":"first "}]}}]}\n\n`,
          `data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"${ReasoningDetailType.Text}","text":"part"}]}}]}\n\n`,
          `data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"${ReasoningDetailType.Text}","text":"","signature":"sig-1"}]}}]}\n\n`,
          `data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"${ReasoningDetailType.Text}","text":"second","signature":"sig-2"}]}}]}\n\n`,
          `data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"${ReasoningDetailType.Summary}","summary":"sum "}]}}]}\n\n`,
          `data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"${ReasoningDetailType.Summary}","summary":"end"}]}}]}\n\n`,
          'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n',
          'data: [DONE]\n\n',
        ]),
    });

    const { stream } = await provider.chat('m').doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);
    const finishPart = parts.find((p) => p.type === 'finish');
    const details =
      (finishPart &&
        finishPart.type === 'finish' &&
        (finishPart.providerMetadata?.melara?.reasoning_details as Array<
          Record<string, unknown>
        >)) ||
      [];

    expect(details).toEqual([
      {
        type: ReasoningDetailType.Text,
        text: 'first part',
        signature: 'sig-1',
      },
      { type: ReasoningDetailType.Text, text: 'second', signature: 'sig-2' },
      { type: ReasoningDetailType.Summary, summary: 'sum end' },
    ]);
    expect(Object.hasOwn(details[0]!, 'format')).toBe(false);
    expect(Object.hasOwn(details[2]!, 'format')).toBe(false);
  });

  it('finalizes reused tool index slots on stream finish and respects receivedUsage on cut check', async () => {
    const provider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"first","arguments":"{\\"a\\":1}"}}]}}]}\n\n',
          'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"second","arguments":"{\\"b\\":2}"}}]}}]}\n\n',
          'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
          'data: [DONE]\n\n',
        ]),
    });

    const { stream } = await provider.chat('m').doStream({ prompt: PROMPT });
    const parts = await convertReadableStreamToArray(stream);
    const calls = parts.filter((p) => p.type === 'tool-call');
    const firstCallIdx = parts.findIndex((p) => p.type === 'tool-call');
    const lastDeltaIdx = parts.reduce(
      (acc, p, idx) => (p.type === 'tool-input-delta' ? idx : acc),
      -1,
    );

    expect(calls).toHaveLength(2);
    expect(calls[0]).toMatchObject({
      toolCallId: 'call_1',
      toolName: 'first',
      input: '{"a":1}',
    });
    expect(calls[1]).toMatchObject({
      toolCallId: 'call_2',
      toolName: 'second',
      input: '{"b":2}',
    });
    expect(lastDeltaIdx).toBeLessThan(firstCallIdx);

    const repairProvider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          'data: {"id":"c2","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_bad","type":"function","function":{"name":"broken","arguments":"{\\"a\\":"}}]}}]}\n\n',
          'data: {"id":"c2","model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\n',
          'data: [DONE]\n\n',
        ]),
    });
    const repairStream = await repairProvider
      .chat('m')
      .doStream({ prompt: PROMPT });
    const repairParts = await convertReadableStreamToArray(repairStream.stream);
    expect(repairParts.filter((p) => p.type === 'error')).toEqual([]);
    expect(repairParts.filter((p) => p.type === 'tool-call')).toMatchObject([
      {
        toolCallId: 'call_bad',
        toolName: 'broken',
        input: '{"a":',
      },
    ]);

    const emptyCutProvider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          'data: {"id":"c3","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_empty","type":"function","function":{"name":"run","arguments":""}}]}}]}\n\n',
          'data: {"id":"c3","model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}\n\n',
          'data: [DONE]\n\n',
        ]),
    });
    const emptyCutStream = await emptyCutProvider
      .chat('m')
      .doStream({ prompt: PROMPT });
    const emptyCutParts = await convertReadableStreamToArray(
      emptyCutStream.stream,
    );
    expect(emptyCutParts.filter((p) => p.type === 'tool-call')).toEqual([]);
    expect(emptyCutParts.find((p) => p.type === 'error')).toMatchObject({
      type: 'error',
      error: { message: messages.errors.toolCallIncomplete },
    });
    expect(emptyCutParts.find((p) => p.type === 'finish')).toMatchObject({
      type: 'finish',
      finishReason: { unified: 'error' },
    });

    const stopCallProvider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          'data: {"id":"c4","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_stop","type":"function","function":{"name":"lookup","arguments":"{\\"q\\":\\"ok\\"}"}}]}}]}\n\n',
          'data: {"id":"c4","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
          'data: [DONE]\n\n',
        ]),
    });
    const stopCallStream = await stopCallProvider
      .chat('m')
      .doStream({ prompt: PROMPT });
    const stopCallParts = await convertReadableStreamToArray(
      stopCallStream.stream,
    );
    expect(stopCallParts.filter((p) => p.type === 'tool-call')).toMatchObject([
      {
        toolCallId: 'call_stop',
        toolName: 'lookup',
        input: '{"q":"ok"}',
      },
    ]);
    expect(stopCallParts.find((p) => p.type === 'finish')).toMatchObject({
      type: 'finish',
      finishReason: { unified: 'stop', raw: 'stop' },
    });

    const stopEmptyProvider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        sseResponse([
          'data: {"id":"c5","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_stop_empty","type":"function","function":{"name":"now","arguments":""}}]}}]}\n\n',
          'data: {"id":"c5","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
          'data: [DONE]\n\n',
        ]),
    });
    const stopEmptyStream = await stopEmptyProvider
      .chat('m')
      .doStream({ prompt: PROMPT });
    const stopEmptyParts = await convertReadableStreamToArray(
      stopEmptyStream.stream,
    );
    expect(stopEmptyParts.filter((p) => p.type === 'tool-call')).toMatchObject([
      {
        toolCallId: 'call_stop_empty',
        toolName: 'now',
        input: '{}',
      },
    ]);
    expect(stopEmptyParts.find((p) => p.type === 'finish')).toMatchObject({
      type: 'finish',
      finishReason: { unified: 'stop', raw: 'stop' },
    });
  });

  it('preserves zdr across speech and transcription models', async () => {
    let speechBody: Record<string, unknown> | undefined;
    let transcriptionForm: FormData | undefined;
    const fetch: typeof globalThis.fetch = async (url, init) => {
      if (String(url).endsWith('/audio/speech')) {
        speechBody = JSON.parse(String(init?.body ?? '{}')) as Record<
          string,
          unknown
        >;
        return new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'content-type': 'audio/mpeg' },
        });
      }
      transcriptionForm = init?.body as FormData;
      return Response.json({ text: 'hello' });
    };
    const provider = createMelara({
      apiKey: 'test',
      fetch,
      extraBody: { provider: { zdr: true, data_collection: 'deny' } },
    });

    await provider.speechModel('tts-1').doGenerate({
      text: 'hi',
      providerOptions: { melara: { provider: { sort: 'price' } } },
    });
    await provider.transcriptionModel('stt-1').doGenerate({
      audio: new Uint8Array([1, 2]),
      mediaType: 'audio/mpeg',
      providerOptions: { melara: { provider: { sort: 'latency' } } },
    });

    expect(speechBody?.provider).toEqual({
      zdr: true,
      data_collection: 'deny',
      sort: 'price',
    });
    expect(JSON.parse(String(transcriptionForm?.get('provider')))).toEqual({
      zdr: true,
      data_collection: 'deny',
      sort: 'latency',
    });
  });
});
