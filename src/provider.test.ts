import { createTestServer } from '@ai-sdk/test-server';
import { streamText } from 'ai';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { MelaraChatLanguageModel } from './chat';
import { DEFAULT_BASE_URL } from './defaults';
import { MelaraEmbeddingModel } from './embedding';
import { MelaraImageModel } from './image';
import { createMelara } from './provider';

describe('createMelara', () => {
  const server = createTestServer({
    [`${DEFAULT_BASE_URL}/chat/completions`]: {
      response: { type: 'stream-chunks', chunks: [] },
    },
  });
  beforeAll(() => server.server.start());
  afterAll(() => server.server.stop());

  it('creates the supported model factories and callable provider', () => {
    const provider = createMelara({ apiKey: 'placeholder' });
    expect(provider.chat('test-model')).toBeInstanceOf(MelaraChatLanguageModel);
    expect(provider.textEmbeddingModel('test-model')).toBeInstanceOf(
      MelaraEmbeddingModel,
    );
    expect(provider.imageModel('test-model')).toBeInstanceOf(MelaraImageModel);
    expect(provider('test-model')).toBeInstanceOf(MelaraChatLanguageModel);
    expect(provider.languageModel('test-model')).toBeInstanceOf(
      MelaraChatLanguageModel,
    );
  });

  it('passes API options to requests', async () => {
    const provider = createMelara({
      apiKey: 'placeholder',
      headers: { 'X-Test-Header': 'test-value' },
      extraBody: { provider: { zdr: true } },
    });
    await streamText({
      model: provider.chat('test-model'),
      messages: [{ role: 'user', content: 'Hello' }],
      maxRetries: 0,
    }).consumeStream();
    expect(server.calls[0]?.requestUrl).toBe(
      `${DEFAULT_BASE_URL}/chat/completions`,
    );
    expect(server.calls[0]?.requestHeaders).toMatchObject({
      authorization: 'Bearer placeholder',
      'x-test-header': 'test-value',
    });
    expect(await server.calls[0]?.requestBodyJson).toMatchObject({
      model: 'test-model',
      provider: { zdr: true },
    });
  });

  it('rejects constructing the callable provider with new', () => {
    expect(() =>
      Reflect.construct(createMelara({ apiKey: 'placeholder' }), [
        'test-model',
      ]),
    ).toThrow(TypeError);
  });
});
