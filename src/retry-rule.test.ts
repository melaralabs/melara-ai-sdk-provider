import { APICallError } from '@ai-sdk/provider';
import { generateImage, generateText } from 'ai';
import { describe, expect, it } from 'vitest';
import { createMelara } from './provider';

type Respond = (url: string) => Response | Promise<Response>;

function gateway(respond: Respond) {
  const calls = { count: 0 };
  const melara = createMelara({
    apiKey: 'test',
    baseURL: 'https://gateway.example/v1',
    fetch: async (input) => {
      calls.count++;
      return respond(String(input));
    },
  });
  return { melara, calls };
}

const json = (
  status: number,
  body: unknown = { error: { message: 'refused' } },
  headers: Record<string, string> = {},
) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  });

const coded = (code: string) => Object.assign(new Error(code), { code });

const fetchFailed = (cause: Error) => () => {
  throw Object.assign(new TypeError('fetch failed'), { cause });
};

const brokenBody = (status: number) => () =>
  new Response(
    new ReadableStream({
      start(controller) {
        controller.error(coded('UND_ERR_SOCKET'));
      },
    }),
    { status, headers: { 'content-type': 'application/json' } },
  );

const prompt = [
  { role: 'user' as const, content: [{ type: 'text' as const, text: 'hi' }] },
];

async function retryable(call: () => PromiseLike<unknown>): Promise<boolean> {
  const error = await Promise.resolve(call()).then(
    () => undefined,
    (reason: unknown) => reason,
  );
  expect(APICallError.isInstance(error)).toBe(true);
  return (error as APICallError).isRetryable;
}

const operations = {
  generate: (melara: ReturnType<typeof createMelara>) =>
    melara('m').doGenerate({ prompt }),
  stream: (melara: ReturnType<typeof createMelara>) =>
    melara('m').doStream({ prompt }),
  embedding: (melara: ReturnType<typeof createMelara>) =>
    melara.embeddingModel('e').doEmbed({ values: ['a'] }),
  image: (melara: ReturnType<typeof createMelara>) =>
    melara.imageModel('i').doGenerate({
      prompt: 'a',
      n: 1,
      size: undefined,
      aspectRatio: undefined,
      seed: undefined,
      files: undefined,
      mask: undefined,
      providerOptions: {},
    }),
};

describe.each(
  Object.entries(operations),
)('retry rule: %s', (name, operation) => {
  const check = (respond: Respond) =>
    retryable(() => operation(gateway(respond).melara));

  it.each([
    400, 401, 402, 403, 404, 408, 409, 413, 422, 501, 504, 524,
  ])('never retries %i', async (status) => {
    expect(await check(() => json(status))).toBe(false);
  });

  it.each([429, 500, 502, 503])('retries %i', async (status) => {
    expect(await check(() => json(status))).toBe(true);
  });

  it.each([
    'UND_ERR_SOCKET',
    'UND_ERR_HEADERS_TIMEOUT',
    'UND_ERR_BODY_TIMEOUT',
    'ECONNRESET',
    'ETIMEDOUT',
    'EPIPE',
  ])('never re-sends after %s', async (code) => {
    expect(await check(fetchFailed(coded(code)))).toBe(false);
  });

  it.each([
    'ECONNREFUSED',
    'ENOTFOUND',
    'EAI_AGAIN',
    'EHOSTUNREACH',
    'ENETUNREACH',
    'UND_ERR_CONNECT_TIMEOUT',
  ])('retries a connect that never got through: %s', async (code) => {
    expect(await check(fetchFailed(coded(code)))).toBe(true);
  });

  it('retries when every address refused the connect', async () => {
    const all = new AggregateError([
      coded('ECONNREFUSED'),
      coded('ENETUNREACH'),
    ]);
    expect(await check(fetchFailed(all))).toBe(true);
  });

  it.skipIf(name === 'stream')(
    'never re-sends when the answer breaks off',
    async () => {
      expect(await check(brokenBody(200))).toBe(false);
    },
  );

  it.each([
    503, 504,
  ])('never re-sends when a %i answer breaks off', async (status) => {
    expect(await check(brokenBody(status))).toBe(false);
  });
});

describe('retry rule: final answers and long waits', () => {
  const check = (respond: Respond) =>
    retryable(() => operations.generate(gateway(respond).melara));

  it.each([
    { error: { code: 'invalid_response', message: 'x' } },
    {
      error: {
        code: '502',
        message: "502: {'error': {'code': 'invalid_response'}}",
      },
    },
    { detail: { error: { code: 'invalid_response' } } },
  ])('never retries a billed invalid_response %#', async (body) => {
    expect(await check(() => json(502, body))).toBe(false);
  });

  it.each<[Record<string, string>, boolean]>([
    [{ 'retry-after': '5' }, true],
    [{ 'retry-after': '6' }, false],
    [{ 'retry-after-ms': '20000' }, false],
    [{ 'retry-after': new Date(Date.now() + 3_600_000).toUTCString() }, false],
  ])('keeps a wait inside ten seconds %j', async (headers, expected) => {
    expect(await check(() => json(429, undefined, headers))).toBe(expected);
  });

  it.each<[string, Respond]>([
    ['a 503', () => json(503)],
    ['a refused connect', fetchFailed(coded('ECONNREFUSED'))],
  ])('never repeats a paid image after %s on download', async (_, download) => {
    const { melara } = gateway((url) =>
      url.endsWith('/images/generations')
        ? json(200, { data: [{ url: 'https://files.example.com/a.png' }] })
        : download(url),
    );
    expect(await retryable(() => operations.image(melara))).toBe(false);
  });
});

describe('retry rule through the AI SDK', () => {
  it.each<[string, Respond]>([
    ['a 504', () => json(504)],
    ['a dropped connection', fetchFailed(coded('UND_ERR_SOCKET'))],
  ])('sends one request on %s', async (_, respond) => {
    const { melara, calls } = gateway(respond);
    await expect(
      generateText({ model: melara('m'), prompt: 'hi' }),
    ).rejects.toThrow();
    expect(calls.count).toBe(1);
  });

  it('sends one billed image on invalid_response', async () => {
    const { melara, calls } = gateway(() =>
      json(502, { error: { code: 'invalid_response', message: 'x' } }),
    );
    await expect(
      generateImage({ model: melara.imageModel('i'), prompt: 'a' }),
    ).rejects.toThrow();
    expect(calls.count).toBe(1);
  });

  it('still retries a 503', async () => {
    const { melara, calls } = gateway(() => json(503));
    await expect(
      generateText({ model: melara('m'), prompt: 'hi', maxRetries: 1 }),
    ).rejects.toThrow();
    expect(calls.count).toBe(2);
  });
});
