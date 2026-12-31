import type { ImageModelV4CallOptions } from '@ai-sdk/provider';

import { InvalidArgumentError } from '@ai-sdk/provider';
import { describe, expect, it } from 'vitest';
import { DEFAULT_BASE_URL } from '../defaults';
import messages from '../locales/en.json';
import { createMelara } from '../provider';
import { MelaraAPIError } from '../schemas/error-response';

const options: ImageModelV4CallOptions = {
  prompt: 'A tree',
  n: 1,
  size: undefined,
  aspectRatio: undefined,
  seed: undefined,
  files: undefined,
  mask: undefined,
  providerOptions: {},
};

function capture(
  body: unknown = { data: [{ b64_json: 'aGVsbG8=' }] },
  status = 200,
) {
  const calls: Array<{
    url: string;
    init?: RequestInit;
    body: Record<string, unknown>;
  }> = [];
  const fetch: typeof globalThis.fetch = async (input, init) => {
    calls.push({
      url: String(input),
      init,
      body:
        init?.body instanceof FormData ? {} : JSON.parse(String(init?.body)),
    });
    return new Response(JSON.stringify(body), {
      status,
      headers: { 'content-type': 'application/json', 'x-test': 'response' },
    });
  };
  const model = createMelara({ apiKey: 'placeholder', fetch }).imageModel(
    'test-model',
  );
  return { calls, model, fetch };
}

describe('MelaraImageModel', () => {
  it('exposes the AI SDK 7 image contract', () => {
    const { model } = capture();
    expect(model.specificationVersion).toBe('v4');
    expect(model.provider).toBe('melara');
    expect(model.modelId).toBe('test-model');
  });

  it('posts standard image generation with base64 output', async () => {
    const { model, calls } = capture();
    const result = await model.doGenerate(options);
    expect(calls[0]?.url).toBe(`${DEFAULT_BASE_URL}/images/generations`);
    expect(calls[0]?.body).toMatchObject({
      model: 'test-model',
      prompt: 'A tree',
      n: 1,
    });
    expect(result.images).toEqual(['aGVsbG8=']);
    expect(result.warnings).toEqual([]);
    expect(result.response.headers?.['x-test']).toBe('response');
  });

  it('preserves size, aspect ratio, seed and call headers', async () => {
    const { model, calls } = capture();
    await model.doGenerate({
      ...options,
      size: '1024x1024',
      aspectRatio: '1:1',
      seed: 42,
      headers: { 'x-test': 'request' },
    });
    expect(calls[0]?.body).toMatchObject({
      size: '1024x1024',
      aspect_ratio: '1:1',
      seed: 42,
    });
    expect(new Headers(calls[0]?.init?.headers).get('x-test')).toBe('request');
  });

  it.each([
    { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 },
    { input_tokens: 2, output_tokens: 3, total_tokens: 5 },
  ])('maps image usage and multiple images', async (usage) => {
    const { model } = capture({
      data: [{ b64_json: 'one' }, { b64_json: 'two' }],
      usage,
    });
    const result = await model.doGenerate(options);
    expect(result.images).toEqual(['one', 'two']);
    expect(result.usage).toEqual({
      inputTokens: 2,
      outputTokens: 3,
      totalTokens: 5,
    });
  });

  it('keeps the existing pass-through precedence and explicit output format', async () => {
    const { fetch, calls } = capture();
    const model = createMelara({
      apiKey: 'placeholder',
      fetch,
      extraBody: { test: 'factory' },
    }).imageModel('test-model', {
      user: 'test-user',
      provider: { zdr: true },
      extraBody: { test: 'model' },
    });
    await model.doGenerate({
      ...options,
      providerOptions: { melara: { test: 'call', response_format: 'url' } },
    });
    expect(calls[0]?.body).toMatchObject({
      test: 'call',
      user: 'test-user',
      provider: { zdr: true },
      response_format: 'url',
    });
  });

  it('passes the abort signal to the transport', async () => {
    const { model, calls } = capture();
    const controller = new AbortController();
    await model.doGenerate({ ...options, abortSignal: controller.signal });
    expect(calls[0]?.init?.signal).toBe(controller.signal);
  });

  it('rejects empty image results', async () => {
    const { model } = capture({ data: [] });
    await expect(model.doGenerate(options)).rejects.toThrow(
      messages.errors.noImages,
    );
  });

  it.each([
    {
      name: 'a blocked image URL',
      url: 'http://127.0.0.1/supplier-host-image.png',
      download: async (): Promise<Response> => new Response('unused'),
    },
    {
      name: 'a connection failure',
      url: 'https://cdn.supplier-host.example/image.png',
      download: async (): Promise<Response> => {
        throw new TypeError(
          'fetch failed: getaddrinfo ENOTFOUND cdn.supplier-host.example',
        );
      },
    },
  ])('keeps $name out of the public image error', async ({ url, download }) => {
    const fetch: typeof globalThis.fetch = async (input) =>
      String(input) === url
        ? download()
        : new Response(JSON.stringify({ data: [{ url }] }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
    const model = createMelara({ apiKey: 'PLACEHOLDER', fetch }).imageModel(
      'test-model',
    );
    const error = await model
      .doGenerate(options)
      .catch((value: unknown) => value);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toBe(messages.errors.imageDownload);
    expect((error as Error).message).not.toContain('supplier-host');
    expect((error as Error & { cause?: unknown }).cause).toBeInstanceOf(Error);
  });

  it('keeps an aborted image download an abort', async () => {
    const url = 'https://cdn.example.com/image.png';
    const fetch: typeof globalThis.fetch = async (input) => {
      if (String(input) === url) {
        throw new DOMException('The operation was aborted.', 'AbortError');
      }
      return new Response(JSON.stringify({ data: [{ url }] }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    };
    const model = createMelara({ apiKey: 'PLACEHOLDER', fetch }).imageModel(
      'test-model',
    );
    await expect(model.doGenerate(options)).rejects.toMatchObject({
      name: 'AbortError',
    });
  });

  it('maps gateway image errors', async () => {
    const { model } = capture({ error: { code: 'no_credits' } }, 402);
    await expect(model.doGenerate(options)).rejects.toMatchObject({
      name: 'MelaraAPIError',
      code: 'no_credits',
      statusCode: 402,
    });
    await expect(model.doGenerate(options)).rejects.toBeInstanceOf(
      MelaraAPIError,
    );
  });

  it.each([
    {
      files: [
        { type: 'file' as const, mediaType: 'image/png', data: 'aGVsbG8=' },
      ],
    },
    {
      files: [
        {
          type: 'file' as const,
          mediaType: 'image/png',
          data: new Uint8Array([1, 2]),
        },
      ],
    },
    {
      files: [{ type: 'url' as const, url: 'data:image/png;base64,AAEC' }],
    },
  ])('routes supported image editing inputs to /images/edits', async (editing) => {
    const { model, calls } = capture();
    const res = await model.doGenerate({ ...options, ...editing });
    expect(res.images).toEqual(['aGVsbG8=']);
    expect(calls[0]?.url).toBe(`${DEFAULT_BASE_URL}/images/edits`);
  });

  it('rejects remote http image edit urls and url masks before a request', async () => {
    const { model, calls } = capture();
    await expect(
      model.doGenerate({
        ...options,
        files: [{ type: 'url' as const, url: 'https://example.com/image.png' }],
      }),
    ).rejects.toBeInstanceOf(InvalidArgumentError);
    await expect(
      model.doGenerate({
        ...options,
        mask: { type: 'url' as const, url: 'https://example.com/mask.png' },
      }),
    ).rejects.toBeInstanceOf(InvalidArgumentError);
    expect(calls).toHaveLength(0);
  });
});
