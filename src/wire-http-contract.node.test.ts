import type { AddressInfo, Socket } from 'node:net';

import crypto from 'node:crypto';
import http from 'node:http';
import {
  embed,
  generateImage,
  experimental_generateSpeech as generateSpeech,
  generateText,
  streamText,
  experimental_transcribe as transcribe,
} from 'ai';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createMelara, MelaraAPIError } from './index';

describe('AI SDK Provider real-TCP HTTP, SSE, and Realtime wire contract', () => {
  let apiServer: http.Server;
  let cdnServer: http.Server;
  let apiBase = '';
  let cdnBase = '';
  const apiCounts = new Map<string, number>();
  const cdnAuthHeaders: Array<string | undefined> = [];
  let wsProtocolsHeader = '';
  const openSockets = new Set<Socket>();

  beforeAll(async () => {
    cdnServer = http.createServer((req, res) => {
      cdnAuthHeaders.push(req.headers.authorization);
      if (req.url === '/img-fail-503.png') {
        res.writeHead(503, { 'content-type': 'text/plain' });
        res.end('down');
        return;
      }
      const png = Buffer.from(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=',
        'base64',
      );
      res.writeHead(200, {
        'content-type': 'image/png',
        'content-length': String(png.length),
      });
      res.end(png);
    });
    await new Promise<void>((resolve) =>
      cdnServer.listen(0, '127.0.0.1', () => resolve()),
    );
    cdnBase = `http://127.0.0.1:${(cdnServer.address() as AddressInfo).port}`;

    apiServer = http.createServer(async (req, res) => {
      const url = new URL(req.url ?? '/', 'http://127.0.0.1');
      const key = `${req.method} ${url.pathname}`;
      const count = (apiCounts.get(key) ?? 0) + 1;
      apiCounts.set(key, count);

      const chunks: Buffer[] = [];
      for await (const c of req) {
        chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      }
      const raw = Buffer.concat(chunks);

      const sendJson = (
        status: number,
        body: unknown,
        headers: Record<string, string> = {},
      ) => {
        const text = JSON.stringify(body);
        res.writeHead(status, {
          'content-type': 'application/json',
          'content-length': String(Buffer.byteLength(text)),
          ...headers,
        });
        res.end(text);
      };

      const sendOneByteSse = (payload: Buffer) => {
        res.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          'cache-control': 'no-cache',
        });
        let idx = 0;
        const pump = () => {
          if (idx >= payload.length) {
            res.end();
            return;
          }
          res.write(payload.subarray(idx, idx + 1));
          idx += 1;
          setImmediate(pump);
        };
        pump();
      };

      if (url.pathname === '/v1/chat/completions') {
        const parsed = JSON.parse(raw.toString('utf8')) as { model?: string };
        const model = parsed.model ?? '';
        if (model === 'detail-403') {
          sendJson(403, {
            detail: {
              error: {
                code: 'route_not_allowed',
                message: 'INTERNAL_SECRET_DIAGNOSTIC',
              },
            },
          });
          return;
        }
        if (model === 'retry-503-then-ok') {
          if (count === 1) {
            sendJson(
              503,
              { error: { code: 'service_unavailable', message: 'busy' } },
              { 'retry-after-ms': '20' },
            );
            return;
          }
          sendJson(200, {
            id: 'ai-ok-1',
            object: 'chat.completion',
            created: 1700000000,
            model,
            choices: [
              {
                index: 0,
                message: { role: 'assistant', content: 'Привет из шлюза' },
                finish_reason: 'stop',
              },
            ],
            usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
          });
          return;
        }
        if (model === 'retry-after-too-long') {
          sendJson(
            429,
            { error: { code: 'rate_limit_exceeded', message: 'wait' } },
            { 'retry-after': '60' },
          );
          return;
        }
        if (model === 'stream-1byte-cyrillic') {
          const c1 = JSON.stringify({
            id: 's1',
            object: 'chat.completion.chunk',
            created: 1700000000,
            model,
            choices: [
              { index: 0, delta: { content: 'Привет ' }, finish_reason: null },
            ],
          });
          const c2 = JSON.stringify({
            id: 's1',
            object: 'chat.completion.chunk',
            created: 1700000000,
            model,
            choices: [
              { index: 0, delta: { content: 'мир' }, finish_reason: 'stop' },
            ],
          });
          sendOneByteSse(
            Buffer.from(
              `data: ${c1}\r\n\r\ndata: ${c2}\r\n\r\ndata: [DONE]\r\n\r\n`,
              'utf8',
            ),
          );
          return;
        }
        if (model === 'stream-abrupt-drop') {
          const c1 = JSON.stringify({
            id: 's2',
            object: 'chat.completion.chunk',
            created: 1700000000,
            model,
            choices: [
              { index: 0, delta: { content: 'partial' }, finish_reason: null },
            ],
          });
          res.writeHead(200, { 'content-type': 'text/event-stream' });
          res.write(`data: ${c1}\n\n`);
          res.destroy();
          return;
        }
      }

      if (url.pathname === '/v1/embeddings') {
        sendJson(200, {
          object: 'list',
          data: [{ object: 'embedding', index: 0, embedding: [0.1, 0.2, 0.3] }],
          model: 'embed-1',
          usage: { prompt_tokens: 2, total_tokens: 2 },
        });
        return;
      }

      if (url.pathname === '/v1/images/generations') {
        const parsed = JSON.parse(raw.toString('utf8')) as { prompt?: string };
        if (parsed.prompt === 'b64') {
          sendJson(200, {
            created: 1700000000,
            data: [
              {
                b64_json:
                  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=',
              },
            ],
          });
          return;
        }
        const imgUrl =
          parsed.prompt === 'loopback-ssrf'
            ? `${cdnBase}/ok.png`
            : parsed.prompt === 'cdn-fail'
              ? 'https://cdn.example.com/img-fail-503.png'
              : 'https://cdn.example.com/ok.png';
        sendJson(200, { created: 1700000000, data: [{ url: imgUrl }] });
        return;
      }

      if (url.pathname === '/v1/audio/speech') {
        const audio = Buffer.from([0x49, 0x44, 0x33, 0x03, 0x00]);
        res.writeHead(200, {
          'content-type': 'audio/mpeg',
          'content-length': String(audio.length),
        });
        res.end(audio);
        return;
      }

      if (url.pathname === '/v1/audio/transcriptions') {
        sendJson(200, { text: 'Кириллица расшифрована', language: 'ru' });
        return;
      }

      if (url.pathname === '/v1/realtime/client_secrets') {
        const parsed = JSON.parse(raw.toString('utf8')) as {
          session?: { model?: string };
        };
        const m = parsed.session?.model ?? '';
        if (m === 'rt-detail-403') {
          sendJson(
            403,
            {
              detail: {
                error: { code: 'route_not_allowed', message: 'secret' },
              },
            },
            { 'x-melara-trace': 'trace-rt-403' },
          );
          return;
        }
        if (m === 'rt-null-code-403') {
          sendJson(403, {
            detail: { error: { code: null, message: 'generic detail error' } },
          });
          return;
        }
        if (m === 'rt-503') {
          sendJson(503, {
            error: { code: 'service_unavailable', message: 'busy' },
          });
          return;
        }
        if (m === 'rt-long-429') {
          sendJson(
            429,
            { error: { code: 'rate_limit_exceeded', message: 'too busy' } },
            { 'retry-after': '120' },
          );
          return;
        }
        if (m === 'rt-slow') {
          const timer = setTimeout(() => {
            if (!res.writableEnded) {
              sendJson(200, { value: 'ek_late', expires_at: 1800000000 });
            }
          }, 2000);
          res.on('close', () => clearTimeout(timer));
          return;
        }
        if (m === 'rt-bad-json') {
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end('not-json');
          return;
        }
        if (m === 'rt-missing-value') {
          sendJson(200, { expires_at: 1800000000 });
          return;
        }
        sendJson(200, { value: 'ek_ai_wire_1', expires_at: 1800000000 });
        return;
      }

      sendJson(404, { error: { code: 'not_found', message: 'missing' } });
    });

    apiServer.on('upgrade', (req, socket) => {
      wsProtocolsHeader = String(req.headers['sec-websocket-protocol'] ?? '');
      const key = req.headers['sec-websocket-key'];
      const accept = crypto
        .createHash('sha1')
        .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
        .digest('base64');
      socket.write(
        'HTTP/1.1 101 Switching Protocols\r\n' +
          'Upgrade: websocket\r\n' +
          'Connection: Upgrade\r\n' +
          `Sec-WebSocket-Accept: ${accept}\r\n` +
          'Sec-WebSocket-Protocol: realtime\r\n\r\n',
      );
      socket.on('close', () => socket.destroy());
    });

    apiServer.on('connection', (socket) => {
      openSockets.add(socket);
      socket.on('close', () => openSockets.delete(socket));
    });
    await new Promise<void>((resolve) =>
      apiServer.listen(0, '127.0.0.1', () => resolve()),
    );
    apiBase = `http://127.0.0.1:${(apiServer.address() as AddressInfo).port}/v1`;
  });

  afterAll(async () => {
    for (const s of openSockets) {
      s.destroy();
    }
    openSockets.clear();
    apiServer.closeAllConnections();
    cdnServer.closeAllConnections();
    await new Promise<void>((resolve) => apiServer.close(() => resolve()));
    await new Promise<void>((resolve) => cdnServer.close(() => resolve()));
  });

  it('unwraps FastAPI detail.error without leaking upstream text and obeys retry boundaries', async () => {
    const provider = createMelara({
      apiKey: 'melara-ai-wire-bearer',
      baseURL: apiBase,
    });

    let caught: unknown;
    try {
      await generateText({
        model: provider('detail-403'),
        prompt: 'hello',
        maxRetries: 2,
      });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(MelaraAPIError);
    const apiErr = caught as MelaraAPIError;
    expect(apiErr.code).toBe('route_not_allowed');
    expect(apiErr.message).not.toContain('INTERNAL_SECRET_DIAGNOSTIC');
    expect(apiErr.isRetryable).toBe(false);

    apiCounts.clear();
    const ok = await generateText({
      model: provider('retry-503-then-ok'),
      prompt: 'hi',
      maxRetries: 2,
    });
    expect(ok.text).toBe('Привет из шлюза');
    expect(apiCounts.get('POST /v1/chat/completions')).toBe(2);

    apiCounts.clear();
    await expect(
      generateText({
        model: provider('retry-after-too-long'),
        prompt: 'hi',
        maxRetries: 2,
      }),
    ).rejects.toBeInstanceOf(MelaraAPIError);
    expect(apiCounts.get('POST /v1/chat/completions')).toBe(1);
  });

  it('streams 1-byte CRLF Cyrillic SSE and handles embeddings, images (no auth leak), speech, transcription, and realtime', async () => {
    const provider = createMelara({
      apiKey: 'melara-ai-wire-bearer',
      baseURL: apiBase,
    });

    const streamed = streamText({
      model: provider('stream-1byte-cyrillic'),
      prompt: 'привет',
      maxRetries: 0,
    });
    const text = await streamed.text;
    expect(text).toBe('Привет мир');

    const emb = await embed({
      model: provider.embeddingModel('embed-1'),
      value: 'hello',
    });
    expect(emb.embedding).toEqual([0.1, 0.2, 0.3]);

    const b64Img = await generateImage({
      model: provider.imageModel('img-1'),
      prompt: 'b64',
    });
    expect(b64Img.image.uint8Array.length).toBeGreaterThan(10);

    // Loopback image URLs must be rejected by validateUrl SSRF protection without contacting cdnServer or retrying billing.
    cdnAuthHeaders.length = 0;
    apiCounts.clear();
    await expect(
      generateImage({
        model: provider.imageModel('img-1'),
        prompt: 'loopback-ssrf',
        maxRetries: 2,
      }),
    ).rejects.toThrow();
    expect(cdnAuthHeaders).toEqual([]);
    expect(apiCounts.get('POST /v1/images/generations')).toBe(1);

    // Public HTTPS CDN URL routed over real TCP to cdnServer verifies zero Authorization leak and no retry on CDN 503.
    const cdnProvider = createMelara({
      apiKey: 'melara-ai-wire-bearer',
      baseURL: apiBase,
      fetch: (input, init) => {
        const urlStr = String(input);
        if (urlStr.startsWith('https://cdn.example.com/')) {
          return globalThis.fetch(
            urlStr.replace('https://cdn.example.com', cdnBase),
            init,
          );
        }
        return globalThis.fetch(input, init);
      },
    });
    cdnAuthHeaders.length = 0;
    const img = await generateImage({
      model: cdnProvider.imageModel('img-1'),
      prompt: 'ok',
    });
    expect(img.image.uint8Array.length).toBeGreaterThan(10);
    expect(cdnAuthHeaders).toEqual([undefined]);

    apiCounts.clear();
    await expect(
      generateImage({
        model: cdnProvider.imageModel('img-1'),
        prompt: 'cdn-fail',
        maxRetries: 2,
      }),
    ).rejects.toThrow();
    expect(apiCounts.get('POST /v1/images/generations')).toBe(1);

    const speech = await generateSpeech({
      model: provider.speechModel('tts-1'),
      text: 'Привет',
    });
    expect(speech.audio.uint8Array.length).toBe(5);

    const sttAudio = new Uint8Array(64_000);
    sttAudio.set([0x49, 0x44, 0x33, 0x03, 0x00]);
    const stt = await transcribe({
      model: provider.transcriptionModel('stt-1'),
      audio: sttAudio,
    });
    expect(stt.text).toBe('Кириллица расшифрована');

    let dropError: unknown;
    const dropStream = streamText({
      model: provider('stream-abrupt-drop'),
      prompt: 'hi',
      onError: ({ error }) => {
        dropError = error;
      },
    });
    let dropText = '';
    try {
      dropText = await dropStream.text;
    } catch (err) {
      dropError ??= err;
    }
    expect(dropError !== undefined || dropText === 'partial').toBe(true);

    const rtModel = provider.experimental_realtime('melara/live');
    const tokenRes = await rtModel.doCreateClientSecret({});
    expect(tokenRes.token).toBe('ek_ai_wire_1');
    const wsCfg = rtModel.getWebSocketConfig({
      token: tokenRes.token,
      url: tokenRes.url,
    });
    const ws = new WebSocket(wsCfg.url, wsCfg.protocols);
    await new Promise<void>((resolve, reject) => {
      ws.addEventListener('open', () => resolve(), { once: true });
      ws.addEventListener('error', (e) => reject(e), { once: true });
    });
    ws.close();
    expect(wsProtocolsHeader).toContain('openai-insecure-api-key.ek_ai_wire_1');

    const rt403 = provider.experimental_realtime('rt-detail-403');
    let caught403: unknown;
    try {
      await rt403.doCreateClientSecret({});
    } catch (err) {
      caught403 = err;
    }
    expect(caught403).toBeInstanceOf(MelaraAPIError);
    expect((caught403 as MelaraAPIError).isRetryable).toBe(false);
    expect(
      (caught403 as MelaraAPIError).responseHeaders?.['x-melara-trace'],
    ).toBe('trace-rt-403');

    const rtNullCode = provider.experimental_realtime('rt-null-code-403');
    await expect(rtNullCode.doCreateClientSecret({})).rejects.toBeInstanceOf(
      MelaraAPIError,
    );

    const rt503 = provider.experimental_realtime('rt-503');
    let caught503: unknown;
    try {
      await rt503.doCreateClientSecret({});
    } catch (err) {
      caught503 = err;
    }
    expect(caught503).toBeInstanceOf(MelaraAPIError);
    expect((caught503 as MelaraAPIError).isRetryable).toBe(true);

    const rtLong429 = provider.experimental_realtime('rt-long-429');
    let caught429: unknown;
    try {
      await rtLong429.doCreateClientSecret({});
    } catch (err) {
      caught429 = err;
    }
    expect(caught429).toBeInstanceOf(MelaraAPIError);
    expect((caught429 as MelaraAPIError).isRetryable).toBe(false);

    const abortCtrl = new AbortController();
    const rtSlow = provider.experimental_realtime('rt-slow');
    const slowPromise = rtSlow.doCreateClientSecret({
      abortSignal: abortCtrl.signal,
    } as Record<string, unknown>);
    abortCtrl.abort();
    await expect(slowPromise).rejects.toThrow();

    const rtBadJson = provider.experimental_realtime('rt-bad-json');
    let caughtBadJson: unknown;
    try {
      await rtBadJson.doCreateClientSecret({});
    } catch (err) {
      caughtBadJson = err;
    }
    expect(caughtBadJson).toBeDefined();
    expect((caughtBadJson as { isRetryable?: boolean }).isRetryable).toBe(
      false,
    );
    const rtMissing = provider.experimental_realtime('rt-missing-value');
    await expect(rtMissing.doCreateClientSecret({})).rejects.toThrow();
  });
});
