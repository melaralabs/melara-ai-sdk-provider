import { convertReadableStreamToArray } from '@ai-sdk/provider-utils/test';
import { jsonSchema, streamText, tool } from 'ai';
import { describe, expect, it } from 'vitest';
import messages from '../locales/en.json';
import { createMelara } from '../provider';

type Call = { id: string; args: string };

function model(calls: Call[], finishReason?: string) {
  const chunk = (choice: Record<string, unknown>) =>
    `data: ${JSON.stringify({ id: 'r', model: 'm', choices: [{ index: 0, ...choice }] })}\n\n`;
  const body =
    chunk({
      delta: {
        tool_calls: calls.map((call, index) => ({
          index,
          id: call.id,
          type: 'function',
          function: { name: 'cleanup', arguments: call.args },
        })),
      },
    }) +
    (finishReason ? chunk({ delta: {}, finish_reason: finishReason }) : '');
  return createMelara({
    apiKey: 'test',
    baseURL: 'https://gateway.example/v1',
    fetch: async () =>
      new Response(body, {
        headers: { 'content-type': 'text/event-stream' },
      }),
  })('m');
}

async function run(calls: Call[], finishReason?: string) {
  const executed: unknown[] = [];
  const errors: string[] = [];
  const inputs: string[] = [];
  const language = model(calls, finishReason);
  const parts = await language.doStream({
    prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
  });
  for (const part of await convertReadableStreamToArray(parts.stream)) {
    if (part.type === 'tool-call') {
      inputs.push(part.input);
    }
    if (part.type === 'error') {
      errors.push((part.error as Error).message);
    }
  }
  const result = streamText({
    model: language,
    prompt: 'hi',
    tools: {
      cleanup: tool({
        inputSchema: jsonSchema<{ only?: string }>({
          type: 'object',
          properties: { only: { type: 'string' } },
        }),
        execute: async (input) => {
          executed.push(input);
          return 'done';
        },
      }),
    },
    onError: () => {},
  });
  await result.consumeStream();
  return { inputs, errors, executed, finishReason: await result.finishReason };
}

describe('a tool call cut off before it was complete', () => {
  it.each([
    '{"only":"draft',
    '',
  ])('is not run when the stream ends without a finish reason %j', async (args) => {
    const outcome = await run([{ id: 'c1', args }]);
    expect(outcome.inputs).toStrictEqual([]);
    expect(outcome.executed).toStrictEqual([]);
    expect(outcome.errors).toStrictEqual([messages.errors.toolCallIncomplete]);
    expect(outcome.finishReason).toBe('error');
  });

  it('runs nothing when one of two calls was cut', async () => {
    const outcome = await run([
      { id: 'c1', args: '{"only":"a"}' },
      { id: 'c2', args: '{"only":"b' },
    ]);
    expect(outcome.inputs).toStrictEqual(['{"only":"a"}']);
    expect(outcome.executed).toStrictEqual([]);
    expect(outcome.finishReason).toBe('error');
  });

  it('passes broken arguments on unchanged, so the tool is not run', async () => {
    const outcome = await run(
      [{ id: 'c1', args: '{"only":"draft' }],
      'tool_calls',
    );
    expect(outcome.inputs).toStrictEqual(['{"only":"draft']);
    expect(outcome.executed).toStrictEqual([]);
  });

  it('still runs a tool that takes no arguments', async () => {
    const outcome = await run([{ id: 'c1', args: '' }], 'tool_calls');
    expect(outcome.executed).toStrictEqual([{}]);
    expect(outcome.errors).toStrictEqual([]);
  });

  it('still runs a complete call when no finish reason arrives', async () => {
    const outcome = await run([{ id: 'c1', args: '{"only":"a"}' }]);
    expect(outcome.executed).toStrictEqual([{ only: 'a' }]);
    expect(outcome.finishReason).toBe('tool-calls');
  });
});
