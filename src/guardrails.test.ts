import { describe, expect, it } from 'vitest';
import messages from './locales/en.json';
import { createMelara } from './provider';

type Melara = ReturnType<typeof createMelara>;

function uploaded(form: FormData): Record<string, unknown> {
  const names = form.getAll('guardrails[]');
  return {
    ...(names.length > 0 && { guardrails: names }),
    ...(form.has('guardrails') && { guardrails: 'sent as one field' }),
  };
}

function gateway(extraBody?: Record<string, unknown>) {
  const bodies: Record<string, unknown>[] = [];
  const melara = createMelara({
    apiKey: 'test',
    baseURL: 'https://gateway.example/v1',
    extraBody,
    fetch: async (_, init) => {
      bodies.push(
        init?.body instanceof FormData
          ? uploaded(init.body)
          : JSON.parse(String(init?.body)),
      );
      return new Response('{"error":{}}', {
        status: 400,
        headers: { 'content-type': 'application/json' },
      });
    },
  });
  return { melara, bodies };
}

type Named = { guardrails?: string[] };
type PerCall = { melara: { guardrails: string[] } } | undefined;

const prompt = [
  { role: 'user' as const, content: [{ type: 'text' as const, text: 'hi' }] },
];

const operations: Record<
  string,
  (melara: Melara, settings: Named, perCall: PerCall) => PromiseLike<unknown>
> = {
  chat: (melara, settings, providerOptions) =>
    melara('m', settings).doGenerate({ prompt, providerOptions }),
  stream: (melara, settings, providerOptions) =>
    melara('m', settings).doStream({ prompt, providerOptions }),
  embedding: (melara, settings, providerOptions) =>
    melara
      .embeddingModel('e', settings)
      .doEmbed({ values: ['a'], providerOptions }),
  image: (melara, settings, providerOptions) =>
    melara.imageModel('i', settings).doGenerate({
      prompt: 'a',
      n: 1,
      size: undefined,
      aspectRatio: undefined,
      seed: undefined,
      files: undefined,
      mask: undefined,
      providerOptions: providerOptions ?? {},
    }),
  speech: (melara, settings, providerOptions) =>
    melara
      .speechModel('v', settings)
      .doGenerate({ text: 'a', providerOptions }),
  transcription: (melara, settings, providerOptions) =>
    melara.transcriptionModel('t', settings).doGenerate({
      audio: new Uint8Array([1]),
      mediaType: 'audio/wav',
      providerOptions,
    }),
};

describe.each(Object.entries(operations))('guardrails: %s', (_, operation) => {
  async function sent(
    settings: Named,
    perCall?: string[],
    extraBody?: Record<string, unknown>,
  ) {
    const { melara, bodies } = gateway(extraBody);
    await Promise.resolve(
      operation(
        melara,
        settings,
        perCall && { melara: { guardrails: perCall } },
      ),
    ).catch(() => {});
    return bodies[0]?.guardrails;
  }

  it('sends the names set on the model', async () => {
    expect(await sent({ guardrails: ['pii'] })).toStrictEqual(['pii']);
  });

  it('adds the names of one call to them', async () => {
    expect(await sent({ guardrails: ['pii'] }, ['x', 'pii'])).toStrictEqual([
      'pii',
      'x',
    ]);
  });

  it('cannot drop a name from a call', async () => {
    expect(await sent({ guardrails: ['pii'] }, [])).toStrictEqual(['pii']);
  });

  it('keeps the names of the whole provider', async () => {
    expect(
      await sent({ guardrails: ['pii'] }, ['x'], { guardrails: ['all'] }),
    ).toStrictEqual(['all', 'pii', 'x']);
  });

  it('sends nothing when no name is set', async () => {
    expect(await sent({})).toBeUndefined();
  });

  it.each<[string, unknown]>([
    ['a function', () => ['x']],
    ['a string', 'x'],
    ['a list holding a non-string', [1]],
  ])('sends no request when the names are %s', async (_, names) => {
    const { melara, bodies } = gateway({ guardrails: names });
    await expect(
      Promise.resolve(operation(melara, { guardrails: ['pii'] }, undefined)),
    ).rejects.toThrow(messages.errors.guardrailNames);
    expect(bodies).toStrictEqual([]);
  });
});
