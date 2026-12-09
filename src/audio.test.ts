import { APICallError } from '@ai-sdk/provider';
import { createProviderRegistry } from 'ai';
import { describe, expect, it } from 'vitest';
import { createMelara } from './provider';

function gateway(respond: () => Response) {
  const sent: { url: string; body: BodyInit | null | undefined }[] = [];
  const melara = createMelara({
    apiKey: 'test',
    baseURL: 'https://gateway.example/v1',
    fetch: async (input, init) => {
      sent.push({ url: String(input), body: init?.body });
      return respond();
    },
  });
  return { melara, sent };
}

const audio = () =>
  new Response(new Uint8Array([1, 2, 3]), {
    headers: { 'content-type': 'audio/mpeg' },
  });

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });

describe('speech', () => {
  it('posts the text and returns the audio bytes', async () => {
    const { melara, sent } = gateway(audio);
    const result = await melara.speechModel('v').doGenerate({
      text: 'hello',
      voice: 'a',
      outputFormat: 'mp3',
      speed: 1.2,
      instructions: 'calm',
    });
    expect(sent[0]?.url).toBe('https://gateway.example/v1/audio/speech');
    expect(JSON.parse(String(sent[0]?.body))).toStrictEqual({
      model: 'v',
      input: 'hello',
      voice: 'a',
      response_format: 'mp3',
      instructions: 'calm',
      speed: 1.2,
    });
    expect(result.audio).toStrictEqual(new Uint8Array([1, 2, 3]));
    expect(result.warnings).toStrictEqual([]);
  });

  it('warns that language is not sent', async () => {
    const { melara, sent } = gateway(audio);
    const result = await melara
      .speechModel('v')
      .doGenerate({ text: 'hello', language: 'fr' });
    expect(JSON.parse(String(sent[0]?.body))).not.toHaveProperty('language');
    expect(result.warnings).toMatchObject([
      { type: 'unsupported', feature: 'language' },
    ]);
  });
});

describe('transcription', () => {
  const wav = new Uint8Array([82, 73, 70, 70, 0, 0, 0, 0, 87, 65, 86, 69]);

  it('uploads the file and maps the answer', async () => {
    const { melara, sent } = gateway(() =>
      json({
        text: 'hello there',
        language: 'en',
        duration: 2.5,
        segments: [{ text: 'hello there', start: 0, end: 2.5 }],
      }),
    );
    const result = await melara.transcriptionModel('w').doGenerate({
      audio: wav,
      mediaType: 'audio/wav',
      providerOptions: {
        melara: {
          language: 'en',
          timestamp_granularities: ['segment'],
          keyterms: ['a', 'b'],
        },
      },
    });
    expect(sent[0]?.url).toBe(
      'https://gateway.example/v1/audio/transcriptions',
    );
    const form = sent[0]?.body as FormData;
    expect(form.get('model')).toBe('w');
    expect((form.get('file') as File).name).toBe('audio.wav');
    expect((form.get('file') as File).size).toBe(wav.length);
    expect(form.get('language')).toBe('en');
    expect(form.get('response_format')).toBe('verbose_json');
    expect(form.getAll('timestamp_granularities[]')).toStrictEqual(['segment']);
    expect(form.getAll('keyterms[]')).toStrictEqual(['a', 'b']);
    expect(result).toMatchObject({
      text: 'hello there',
      language: 'en',
      durationInSeconds: 2.5,
      segments: [{ text: 'hello there', startSecond: 0, endSecond: 2.5 }],
    });
  });

  it('sends the standard timestamp option of newer AI SDK releases', async () => {
    const { melara, sent } = gateway(() => json({ text: 'ok' }));
    await melara.transcriptionModel('w').doGenerate({
      audio: 'AQID',
      mediaType: 'audio/mpeg',
      ...{ timestampGranularities: ['word'] },
    });
    const form = sent[0]?.body as FormData;
    expect(form.getAll('timestamp_granularities[]')).toStrictEqual(['word']);
    expect(form.get('response_format')).toBe('verbose_json');
  });

  it('returns word times and keeps speaker labels', async () => {
    const words = [{ word: 'hi', start: 0, end: 1, speaker: 2 }];
    const { melara } = gateway(() => json({ text: 'hi', words }));
    const result = await melara
      .transcriptionModel('w')
      .doGenerate({ audio: 'AQID', mediaType: 'audio/mpeg' });
    expect(result).toMatchObject({
      words: [{ text: 'hi', startSecond: 0, endSecond: 1 }],
      providerMetadata: { melara: { words } },
    });
  });

  it('never sends a Content-Type with the upload', async () => {
    const seen: (string | null)[] = [];
    const melara = createMelara({
      apiKey: 'test',
      baseURL: 'https://gateway.example/v1',
      headers: { 'Content-Type': 'application/json' },
      fetch: async (_, init) => {
        seen.push(new Headers(init?.headers).get('content-type'));
        return json({ text: 'ok' });
      },
    });
    await melara.transcriptionModel('w').doGenerate({
      audio: 'AQID',
      mediaType: 'audio/mpeg',
      headers: { 'content-type': 'text/plain' },
    });
    expect(seen).toStrictEqual([null]);
  });

  it('takes base64 audio and asks for plain JSON by default', async () => {
    const { melara, sent } = gateway(() => json({ text: 'ok' }));
    const result = await melara
      .transcriptionModel('w')
      .doGenerate({ audio: 'AQID', mediaType: 'audio/mpeg' });
    const form = sent[0]?.body as FormData;
    expect((form.get('file') as File).name).toBe('audio.mp3');
    expect((form.get('file') as File).size).toBe(3);
    expect(form.has('response_format')).toBe(false);
    expect(result.segments).toStrictEqual([]);
  });
});

describe('audio models', () => {
  it('are found through a provider registry', () => {
    const registry = createProviderRegistry({
      melara: gateway(audio).melara,
    });
    expect(registry.speechModel('melara:v').modelId).toBe('v');
    expect(registry.transcriptionModel('melara:w').modelId).toBe('w');
  });

  it.each([
    [
      'speech',
      (melara: ReturnType<typeof createMelara>) =>
        melara.speechModel('v').doGenerate({ text: 'a' }),
    ],
    [
      'transcription',
      (melara: ReturnType<typeof createMelara>) =>
        melara
          .transcriptionModel('w')
          .doGenerate({ audio: 'AQID', mediaType: 'audio/mpeg' }),
    ],
  ])('follow the retry rule: %s', async (_, call) => {
    for (const [status, retried] of [
      [504, false],
      [503, true],
    ] as const) {
      const { melara } = gateway(() => json({ error: {} }, status));
      const error = await Promise.resolve(call(melara)).then(
        () => undefined,
        (reason: unknown) => reason,
      );
      expect(APICallError.isInstance(error) && error.isRetryable).toBe(retried);
    }
  });
});
