import { APICallError } from '@ai-sdk/provider';
import { describe, expect, it } from 'vitest';
import endpoints from '../../endpoints.json';
import { createMelara } from '../provider';

const apiKey = ['test', 'realtime', 'key'].join('-');

function capture(response: Response) {
  const calls: Array<{ url: string; headers: Headers; body: unknown }> = [];
  const fetch: typeof globalThis.fetch = async (input, init) => {
    calls.push({
      url: String(input),
      headers: new Headers(init?.headers),
      body: JSON.parse(String(init?.body)),
    });
    return response;
  };
  return { fetch, calls };
}

describe('Melara realtime', () => {
  it('creates a client secret on the default host and returns its socket address', async () => {
    const { fetch, calls } = capture(
      Response.json({ value: 'short-lived', expires_at: 1_900_000_000 }),
    );
    const provider = createMelara({ apiKey, appName: 'Example', fetch });
    const token = await provider.experimental_realtime.getToken({
      model: 'voice-model',
      expiresAfterSeconds: 120,
      sessionConfig: { instructions: 'Be brief.', voice: 'alloy' },
    });

    expect(calls[0]?.url).toBe(`${endpoints.baseUrl}/realtime/client_secrets`);
    expect(calls[0]?.headers.get('authorization')).toBe(`Bearer ${apiKey}`);
    expect(calls[0]?.headers.get('x-melara-app-name')).toBe('Example');
    expect(calls[0]?.body).toEqual({
      session: { type: 'realtime', model: 'voice-model' },
      expires_after: { anchor: 'created_at', seconds: 120 },
    });
    const socket = new URL(token.url);
    expect(socket.protocol).toBe('wss:');
    expect(`${socket.host}${socket.pathname}`).toBe(
      `${new URL(endpoints.baseUrl).host}/v1/realtime`,
    );
    expect(socket.searchParams.get('model')).toBe('voice-model');
    expect(token).toMatchObject({
      token: 'short-lived',
      expiresAt: 1_900_000_000,
    });
  });

  it('follows a configured base address, including plain HTTP', async () => {
    const { fetch, calls } = capture(Response.json({ value: 'short-lived' }));
    const token = await createMelara({
      apiKey,
      baseURL: 'http://127.0.0.1:4300/v1/',
      fetch,
    }).experimental_realtime.getToken({ model: 'voice-model' });
    expect(calls[0]?.url).toBe(
      'http://127.0.0.1:4300/v1/realtime/client_secrets',
    );
    expect(calls[0]?.body).toEqual({
      session: { type: 'realtime', model: 'voice-model' },
    });
    expect(token.url).toBe('ws://127.0.0.1:4300/v1/realtime?model=voice-model');
  });

  it('reports a refused client secret as an API call error', async () => {
    const { fetch } = capture(
      Response.json({ error: { code: 'plan_key' } }, { status: 403 }),
    );
    const pending = createMelara({
      apiKey,
      fetch,
    }).experimental_realtime.getToken({ model: 'voice-model' });
    await expect(pending).rejects.toBeInstanceOf(APICallError);
    await expect(pending).rejects.toMatchObject({ statusCode: 403 });
  });

  it('authenticates the browser socket with the secret subprotocol', () => {
    const model = createMelara({ apiKey }).experimental_realtime('voice-model');
    expect(model.provider).toBe('melara.realtime');
    expect(model.specificationVersion).toBe('v4');
    expect(
      model.getWebSocketConfig({
        token: 'short-lived',
        url: 'wss://gateway.example/v1/realtime?model=voice-model',
      }),
    ).toEqual({
      url: 'wss://gateway.example/v1/realtime?model=voice-model',
      protocols: ['realtime', 'openai-insecure-api-key.short-lived'],
    });
  });

  it('maps session settings and events for the relayed protocol', () => {
    const model = createMelara({ apiKey }).experimental_realtime('voice-model');
    expect(
      model.serializeClientEvent({
        type: 'response-create',
        options: { modalities: ['text'] },
      }),
    ).toEqual({
      type: 'response.create',
      response: { output_modalities: ['text'] },
    });
    expect(
      model.parseServerEvent({
        type: 'response.output_text.delta',
        response_id: 'r1',
        item_id: 'i1',
        delta: 'Hi',
      }),
    ).toMatchObject({ type: 'text-delta', delta: 'Hi', responseId: 'r1' });
  });
});
