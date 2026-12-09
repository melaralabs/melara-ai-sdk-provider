import type { LanguageModelV4CallOptions } from '@ai-sdk/provider';
import type { MelaraChatSettings } from '../types/melara-chat-settings';

import { describe, expect, it } from 'vitest';
import messages from '../locales/en.json';
import { createMelara } from '../provider';

async function send(
  options: Partial<LanguageModelV4CallOptions>,
  settings?: MelaraChatSettings,
  stream = false,
) {
  let body: {
    reasoning?: unknown;
    reasoning_effort?: unknown;
    tools?: { function: { strict?: boolean } }[];
  } = {};
  const model = createMelara({
    apiKey: 'test',
    baseURL: 'https://gateway.example/v1',
    fetch: async (_, init) => {
      body = JSON.parse(String(init?.body));
      return stream
        ? new Response('data: [DONE]\n\n', {
            headers: { 'content-type': 'text/event-stream' },
          })
        : new Response(
            JSON.stringify({
              id: 'r',
              model: 'm',
              choices: [
                {
                  index: 0,
                  message: { role: 'assistant', content: 'ok' },
                  finish_reason: 'stop',
                },
              ],
            }),
            { headers: { 'content-type': 'application/json' } },
          );
    },
  })('m', settings);
  const call: LanguageModelV4CallOptions = {
    prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    ...options,
  };
  const result = stream
    ? await model.doStream(call)
    : await model.doGenerate(call);
  return { body, warnings: result.warnings };
}

describe.each([false, true])('standard call options, stream %s', (stream) => {
  it('sends the reasoning level', async () => {
    const { body } = await send({ reasoning: 'high' }, undefined, stream);
    expect(body.reasoning).toStrictEqual({ effort: 'high' });
  });

  it('keeps the other reasoning settings of the model', async () => {
    const { body } = await send(
      { reasoning: 'low' },
      { reasoning: { exclude: true, max_tokens: 100 } },
      stream,
    );
    expect(body.reasoning).toStrictEqual({ exclude: true, effort: 'low' });
  });

  it.each([
    undefined,
    'provider-default',
  ] as const)('uses the model settings for %s', async (reasoning) => {
    const { body } = await send(
      { reasoning },
      { reasoning: { effort: 'minimal' } },
      stream,
    );
    expect(body.reasoning).toStrictEqual({ effort: 'minimal' });
  });

  it('lets providerOptions win', async () => {
    const { body } = await send(
      {
        reasoning: 'high',
        providerOptions: { melara: { reasoning: { effort: 'low' } } },
      },
      undefined,
      stream,
    );
    expect(body.reasoning).toStrictEqual({ effort: 'low' });
  });

  it('does not mix with providerOptions reasoning_effort', async () => {
    const { body } = await send(
      {
        reasoning: 'high',
        providerOptions: { melara: { reasoning_effort: 'low' } },
      },
      undefined,
      stream,
    );
    expect(body.reasoning).toBeUndefined();
    expect(body.reasoning_effort).toBe('low');
  });

  it.each([true, false])('sends tool strict %s', async (strict) => {
    const { body, warnings } = await send(
      {
        tools: [
          {
            type: 'function',
            name: 't',
            inputSchema: { type: 'object' },
            strict,
          },
        ],
      },
      undefined,
      stream,
    );
    expect(body.tools?.[0]?.function.strict).toBe(strict);
    expect(warnings).toStrictEqual([]);
  });

  it('warns that input examples are not sent', async () => {
    const { body, warnings } = await send(
      {
        tools: [
          {
            type: 'function',
            name: 't',
            inputSchema: { type: 'object' },
            inputExamples: [{ input: { a: 'x' } }],
          },
        ],
      },
      undefined,
      stream,
    );
    expect(JSON.stringify(body.tools)).not.toContain('inputExamples');
    expect(body.tools?.[0]?.function).not.toHaveProperty('strict');
    expect(warnings).toStrictEqual([
      {
        type: 'unsupported',
        feature: 'inputExamples',
        details: messages.warnings.inputExamples,
      },
    ]);
  });
});
