import {
  APICallError,
  InvalidArgumentError,
  InvalidResponseDataError,
} from '@ai-sdk/provider';
import { generateSpeech } from 'ai';
import { describe, expect, it } from 'vitest';
import { MelaraChatLanguageModel } from './chat';
import { convertToMelaraChatMessages } from './chat/convert-to-melara-chat-messages';
import { createMelara } from './provider';
import { computeTokenUsage } from './utils/compute-token-usage';
import {
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from './utils/workflow-serde';

const JSON_HEADERS = { 'content-type': 'application/json' };

describe('Wave 2 AI SDK v4 parity', () => {
  it('preserves non-secret provider config across workflow serialization without leaking secrets', () => {
    const provider = createMelara({
      apiKey: 'sk-secret-value',
      baseURL: 'https://custom.melara.example/api/v1',
      appName: 'Demo',
      appUrl: 'https://demo.example',
      headers: {
        Authorization: 'Bearer sk-header-secret',
        'Proxy-Authorization': 'Basic sk-proxy-secret',
        'x-api-key': 'sk-alt-1',
        'x-melara-api-key': 'sk-melara-alt',
        'x-melara-user-api-key': 'sk-user-alt',
        'API-Key': 'sk-azure-alt',
        'x-goog-api-key': 'sk-google-alt',
        'Ocp-Apim-Subscription-Key': 'sk-apim-alt',
        'x-mcp-auth': 'sk-mcp-alt',
        Cookie: 'session=sk-cookie-alt',
        'Set-Cookie': 'session=sk-set-cookie-alt',
        'X-Custom-Token': 'sk-custom-token',
        'X-Vendor-Secret': 'sk-vendor-secret',
        'X-Melara-App-Categories': 'cli-agent',
        'X-Custom-Trace': 'trace-1',
      },
      extraBody: {
        provider: { zdr: 'verified', verified_zdr: true },
        guardrails: ['strict'],
        api_key: 'sk-body-secret',
        nested: { access_token: 'sk-nested-secret', keep: 'yes' },
      },
      fetch: async () => new Response('{}', { headers: JSON_HEADERS }),
    });
    const chat = provider.chat('model-a', {
      user: 'u1',
      provider: { zdr: 'verified', verified_zdr: true },
    });
    const serialized = MelaraChatLanguageModel[WORKFLOW_SERIALIZE](chat);
    const dumped = JSON.stringify(serialized);
    for (const secret of [
      'sk-secret-value',
      'sk-header-secret',
      'sk-proxy-secret',
      'sk-alt-1',
      'sk-melara-alt',
      'sk-user-alt',
      'sk-azure-alt',
      'sk-google-alt',
      'sk-apim-alt',
      'sk-mcp-alt',
      'sk-cookie-alt',
      'sk-set-cookie-alt',
      'sk-custom-token',
      'sk-vendor-secret',
      'sk-body-secret',
      'sk-nested-secret',
    ]) {
      expect(dumped).not.toContain(secret);
    }
    expect(serialized).toEqual({
      modelId: 'model-a',
      settings: {
        user: 'u1',
        provider: { zdr: 'verified', verified_zdr: true },
      },
      config: {
        baseURL: 'https://custom.melara.example/api/v1',
        extraBody: {
          provider: { zdr: 'verified', verified_zdr: true },
          guardrails: ['strict'],
          nested: { keep: 'yes' },
        },
        appName: 'Demo',
        appUrl: 'https://demo.example',
        headers: {
          'X-Melara-App-Categories': 'cli-agent',
          'X-Custom-Trace': 'trace-1',
        },
        compatibility: 'strict',
      },
    });
    const restored = MelaraChatLanguageModel[WORKFLOW_DESERIALIZE](serialized);
    expect(restored.modelId).toBe('model-a');
    expect(restored.settings.provider).toEqual({
      zdr: 'verified',
      verified_zdr: true,
    });

    const prevKey = process.env.MELARA_API_KEY;
    process.env.MELARA_API_KEY = 'sk-env-restored';
    try {
      const legacyProvider = createMelara({
        apiKey: 'sk-init',
        headers: {
          'X-Title': 'Legacy App',
          'HTTP-Referer': 'https://legacy.example',
        },
      });
      const legacySerialized = MelaraChatLanguageModel[WORKFLOW_SERIALIZE](
        legacyProvider.chat('model-b'),
      );
      const legacyRestored =
        MelaraChatLanguageModel[WORKFLOW_DESERIALIZE](legacySerialized);
      const restoredHeaders = (
        legacyRestored as unknown as {
          config: { headers: () => Record<string, string | undefined> };
        }
      ).config.headers();
      expect(restoredHeaders['X-Melara-App-Name']).toBe('Legacy App');
      expect(restoredHeaders['X-Melara-App-Url']).toBe(
        'https://legacy.example',
      );
      expect(restoredHeaders['X-Title']).toBeUndefined();
      expect(restoredHeaders['HTTP-Referer']).toBeUndefined();
    } finally {
      if (prevKey === undefined) {
        delete process.env.MELARA_API_KEY;
      } else {
        process.env.MELARA_API_KEY = prevKey;
      }
    }
  });

  it('maps image detail, video processing, assistant part cache_control, tool cache_control, and usage details', async () => {
    const messages = convertToMelaraChatMessages([
      {
        role: 'user',
        content: [
          {
            type: 'file',
            data: { type: 'url', url: new URL('https://example.com/a.png') },
            mediaType: 'image/png',
            providerOptions: { melara: { detail: 'original' } },
          },
          {
            type: 'file',
            data: { type: 'url', url: new URL('https://example.com/v.mp4') },
            mediaType: 'video/mp4',
            providerOptions: { melara: { videoProcessing: 'agentic' } },
          },
        ],
      },
      {
        role: 'assistant',
        content: [
          {
            type: 'text',
            text: 'cached',
            providerOptions: {
              melara: { cacheControl: { type: 'ephemeral' } },
            },
          },
          { type: 'text', text: 'tail' },
        ],
      },
    ]);
    expect(messages[0]).toMatchObject({
      role: 'user',
      content: [
        {
          type: 'image_url',
          image_url: { url: 'https://example.com/a.png', detail: 'original' },
        },
        {
          type: 'video_url',
          video_url: {
            url: 'https://example.com/v.mp4',
            processing: 'agentic',
          },
        },
      ],
    });
    expect(messages[1]).toMatchObject({
      role: 'assistant',
      content: [
        {
          type: 'text',
          text: 'cached',
          cache_control: { type: 'ephemeral' },
        },
        { type: 'text', text: 'tail' },
      ],
    });

    let sentBody: Record<string, unknown> = {};
    const provider = createMelara({
      apiKey: 'test',
      fetch: async (_url, init) => {
        sentBody = JSON.parse(String(init?.body ?? '{}'));
        return new Response(
          JSON.stringify({
            id: 'c1',
            model: 'm1',
            choices: [
              {
                index: 0,
                message: { role: 'assistant', content: 'ok' },
                finish_reason: 'stop',
              },
            ],
            usage: {
              prompt_tokens: 10,
              completion_tokens: 5,
              total_tokens: 15,
              prompt_tokens_details: {
                cached_tokens: 2,
                cache_write_tokens: 3,
                cache_write_tokens_details: {
                  ttl_30m_tokens: 2,
                  ttl_12h_tokens: 1,
                },
              },
              server_tool_use_details: {
                web_fetch_requests: 4,
              },
            },
          }),
          { headers: JSON_HEADERS },
        );
      },
    });
    const res = await provider
      .chat('m1', { reasoning: { effort: 'max' } })
      .doGenerate({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        tools: [
          {
            type: 'function',
            name: 'lookup',
            inputSchema: { type: 'object', properties: {} },
            providerOptions: {
              melara: { cacheControl: { type: 'ephemeral' } },
            },
          },
        ],
      });
    expect(
      (sentBody.tools as Array<Record<string, unknown>>)[0]?.cache_control,
    ).toEqual({
      type: 'ephemeral',
    });
    expect(sentBody.reasoning).toEqual({ effort: 'max' });
    expect(
      (res.usage.raw as Record<string, unknown>)?.server_tool_use_details,
    ).toEqual({
      web_fetch_requests: 4,
    });
    const usage = computeTokenUsage({
      prompt_tokens: 10,
      completion_tokens: 5,
      prompt_tokens_details: {
        cached_tokens: 2,
        cache_write_tokens: 3,
        cache_write_tokens_details: { ttl_30m_tokens: 2, ttl_12h_tokens: 1 },
      },
      server_tool_use_details: { web_fetch_requests: 4 },
    });
    expect(usage.raw).toMatchObject({
      prompt_tokens_details: {
        cache_write_tokens_details: { ttl_30m_tokens: 2, ttl_12h_tokens: 1 },
      },
      server_tool_use_details: { web_fetch_requests: 4 },
    });
  });

  it('forwards embedding dimensions', async () => {
    let sentBody: Record<string, unknown> = {};
    const provider = createMelara({
      apiKey: 'test',
      fetch: async (_url, init) => {
        sentBody = JSON.parse(String(init?.body ?? '{}'));
        return new Response(
          JSON.stringify({
            object: 'list',
            model: 'emb-1',
            data: [{ object: 'embedding', index: 0, embedding: [0.1, 0.2] }],
            usage: { prompt_tokens: 4, total_tokens: 4 },
          }),
          { headers: JSON_HEADERS },
        );
      },
    });
    await provider.embeddingModel('emb-1', { dimensions: 256 }).doEmbed({
      values: ['hello'],
    });
    expect(sentBody.dimensions).toBe(256);
  });

  it('supports multipart and canonical data-URL image edits, rejects http URLs and >16 files', async () => {
    const calls: Array<{
      url: string;
      body: BodyInit | null | undefined;
    }> = [];
    const pngBytes = new Uint8Array([137, 80, 78, 71]);
    const provider = createMelara({
      apiKey: 'test',
      baseURL: 'https://gw.test/v1',
      fetch: async (url, init) => {
        const u = String(url);
        if (u.startsWith('https://cdn.test/')) {
          return new Response(pngBytes, {
            headers: { 'content-type': 'image/png' },
          });
        }
        calls.push({ url: u, body: init?.body });
        return new Response(
          JSON.stringify({
            created: 1,
            expires_at: 1999999999,
            data: [
              { url: 'https://cdn.test/out.png', media_type: 'image/png' },
            ],
          }),
          { headers: JSON_HEADERS },
        );
      },
    });
    const imgModel = provider.imageModel('img-1');
    expect(imgModel.supportsFileInputs).toBe(true);
    expect(imgModel.supportsMaskInputs).toBe(true);

    const editRes = await imgModel.doGenerate({
      prompt: 'edit me',
      n: 1,
      size: undefined,
      aspectRatio: undefined,
      seed: undefined,
      files: [{ type: 'file', mediaType: 'image/jpeg', data: pngBytes }],
      mask: { type: 'file', mediaType: 'image/webp', data: pngBytes },
      providerOptions: { melara: { provider: { zdr: true } } },
    });
    expect(calls[0]?.url).toBe('https://gw.test/v1/images/edits');
    expect(calls[0]?.body).toBeInstanceOf(FormData);
    const fd = calls[0]?.body as FormData;
    expect((fd.get('image') as File).name).toBe('image_0.jpg');
    expect((fd.get('mask') as File).name).toBe('mask.webp');
    expect(editRes.providerMetadata?.melara).toEqual({
      expires_at: 1999999999,
      images: [{ url: 'https://cdn.test/out.png', media_type: 'image/png' }],
    });

    await imgModel.doGenerate({
      prompt: 'inline data url edit',
      n: 1,
      size: undefined,
      aspectRatio: undefined,
      seed: undefined,
      files: [{ type: 'url', url: 'data:image/png;base64,AAEC' }],
      mask: undefined,
      providerOptions: {},
    });
    expect(calls[1]?.url).toBe('https://gw.test/v1/images/edits');
    expect(JSON.parse(String(calls[1]?.body))).toMatchObject({
      response_format: 'b64_json',
      images: [{ image_url: 'data:image/png;base64,AAEC' }],
    });

    await expect(
      imgModel.doGenerate({
        prompt: 'remote url rejected',
        n: 1,
        size: undefined,
        aspectRatio: undefined,
        seed: undefined,
        files: [{ type: 'url', url: 'https://example.com/in.png' }],
        mask: undefined,
        providerOptions: {},
      }),
    ).rejects.toThrow();

    await expect(
      imgModel.doGenerate({
        prompt: 'too many',
        n: 1,
        size: undefined,
        aspectRatio: undefined,
        seed: undefined,
        files: Array.from({ length: 17 }, () => ({
          type: 'url' as const,
          url: 'data:image/png;base64,AAEC',
        })),
        mask: undefined,
        providerOptions: {},
      }),
    ).rejects.toThrow(/16/);
  });

  it('downloads signed speech audio for generateSpeech and wraps malformed JSON URL responses', async () => {
    const audioBytes = new Uint8Array([1, 2, 3, 4]);
    const authHeadersSeen: Array<string | null> = [];
    const provider = createMelara({
      apiKey: 'secret-key',
      baseURL: 'https://gw.test/v1',
      fetch: async (url, init) => {
        const u = String(url);
        authHeadersSeen.push(new Headers(init?.headers).get('authorization'));
        if (u === 'https://cdn.test/speech.mp3') {
          return new Response(audioBytes, {
            headers: { 'content-type': 'audio/mpeg' },
          });
        }
        return new Response(
          JSON.stringify({
            url: 'https://cdn.test/speech.mp3',
            expires_at: 1888888888,
            media_type: 'audio/mpeg',
          }),
          { headers: JSON_HEADERS },
        );
      },
    });
    const res = await generateSpeech({
      model: provider.speechModel('tts-1'),
      text: 'hello',
      providerOptions: { melara: { output_delivery: 'url' } },
    });
    expect(res.audio.uint8Array).toEqual(audioBytes);
    expect(res.providerMetadata?.melara).toEqual({
      url: 'https://cdn.test/speech.mp3',
      expiresAt: 1888888888,
      mediaType: 'audio/mpeg',
    });
    expect(authHeadersSeen[0]).toBe('Bearer secret-key');
    expect(authHeadersSeen[1]).toBeNull();

    const badProvider = createMelara({
      apiKey: 'test',
      fetch: async () => new Response('{bad json', { headers: JSON_HEADERS }),
    });
    await expect(
      badProvider.speechModel('tts-1').doGenerate({
        text: 'hello',
        providerOptions: { melara: { output_delivery: 'url' } },
      }),
    ).rejects.toBeInstanceOf(InvalidResponseDataError);
  });

  it('enforces real gateway shapes for reranking, video polling, decisions, and extractions', async () => {
    const seen: Array<{ url: string; method: string; body: string }> = [];
    let videoPolls = 0;
    const provider = createMelara({
      apiKey: 'test',
      baseURL: 'https://gw.test/v1',
      fetch: async (url, init) => {
        const u = String(url);
        const method = init?.method ?? 'GET';
        const body = typeof init?.body === 'string' ? init.body : '';
        seen.push({ url: u, method, body });
        if (u.endsWith('/rerank')) {
          return new Response(
            JSON.stringify({
              id: 'rr_1',
              model: 'rerank-1',
              results: [
                { index: 1, relevance_score: 0.9 },
                { index: 0, relevance_score: 0.2 },
              ],
            }),
            { headers: JSON_HEADERS },
          );
        }
        if (u === 'https://gw.test/v1/videos' && method === 'POST') {
          const parsed = JSON.parse(body || '{}');
          if (
            parsed.frame_images &&
            !parsed.frame_images.every(
              (f: Record<string, unknown>) =>
                f.type === 'image_url' &&
                typeof (f.image_url as { url?: unknown })?.url === 'string' &&
                (f.frame_type === 'first_frame' ||
                  f.frame_type === 'last_frame'),
            )
          ) {
            return new Response('invalid frame_images', { status: 400 });
          }
          if (
            parsed.input_references &&
            !parsed.input_references.every((r: Record<string, unknown>) =>
              r.type === 'image_url'
                ? typeof (r.image_url as { url?: unknown })?.url === 'string'
                : r.type === 'video_url' &&
                  typeof (r.video_url as { url?: unknown })?.url === 'string' &&
                  (r.media_type === 'video/mp4' ||
                    r.media_type === 'video/webm' ||
                    r.media_type === 'video/quicktime'),
            )
          ) {
            return new Response('invalid input_references', { status: 400 });
          }
          if ('webhook_url' in parsed) {
            return new Response('use callback_url', { status: 400 });
          }
          return new Response(
            JSON.stringify({ id: 'video_abc', status: 'queued' }),
            { headers: JSON_HEADERS },
          );
        }
        if (u === 'https://gw.test/v1/videos/video_abc' && method === 'GET') {
          videoPolls += 1;
          return new Response(
            JSON.stringify({
              id: 'video_abc',
              status: videoPolls >= 2 ? 'completed' : 'in_progress',
            }),
            { headers: JSON_HEADERS },
          );
        }
        if (u === 'https://gw.test/v1/videos/video_expired') {
          return new Response(
            JSON.stringify({
              id: 'video_expired',
              status: 'expired',
              error: 'job expired',
            }),
            { headers: JSON_HEADERS },
          );
        }
        if (u === 'https://gw.test/v1/videos/video_poll_500') {
          return new Response(
            JSON.stringify({ error: { code: 500, message: 'boom' } }),
            { status: 500, headers: JSON_HEADERS },
          );
        }
        if (u === 'https://gw.test/v1/videos/video_abc/content') {
          return new Response(new Uint8Array([1, 2, 3]), {
            headers: { 'content-type': 'video/mp4' },
          });
        }
        if (u.endsWith('/systemone')) {
          return new Response(
            JSON.stringify({
              model: 'dec-1',
              answers: { ok: { type: 'noul', noul: 0.85 } },
              usage: { input_tokens: 10, output_tokens: 2 },
            }),
            { headers: JSON_HEADERS },
          );
        }
        if (u.endsWith('/extractions')) {
          const parsed = JSON.parse(body);
          if ('guardrails' in parsed) {
            return new Response('guardrails forbidden', { status: 400 });
          }
          if (
            parsed.assets?.asset_0 &&
            !('data_base64' in parsed.assets.asset_0)
          ) {
            return new Response('data_base64 required', { status: 400 });
          }
          return new Response(
            JSON.stringify({
              id: 'ex_1',
              model: 'ext-1',
              answers: { total: { type: 'number', value: 42, p_null: 0.05 } },
              usage: {
                input_tokens: 37,
                output_tokens: 6,
                state_tokens: 20,
                image_tokens: 12,
                schema_tokens: 5,
                passes: 2,
                cost: 0.01,
              },
            }),
            { headers: JSON_HEADERS },
          );
        }
        return new Response('not found', { status: 404 });
      },
    });

    const rr = await provider.rerankingModel('rerank-1').doRerank({
      query: 'melara',
      documents: { type: 'text', values: ['a', 'b'] },
      topN: 2,
    });
    expect(rr.ranking).toEqual([
      { index: 1, relevanceScore: 0.9 },
      { index: 0, relevanceScore: 0.2 },
    ]);

    const videoModel = provider.videoModel('vid-1', {
      pollIntervalMs: 1,
      maxPollAttempts: 5,
    });
    const vid = await videoModel.doGenerate({
      prompt: 'waves',
      n: 1,
      aspectRatio: undefined,
      resolution: undefined,
      duration: 5,
      fps: undefined,
      seed: undefined,
      image: undefined,
      frameImages: [
        {
          image: { type: 'url', url: 'https://example.com/frame.png' },
          frameType: 'first_frame',
        },
      ],
      inputReferences: [
        {
          type: 'url',
          url: 'https://example.com/ref.png',
          mediaType: 'image/png',
        },
        {
          type: 'url',
          url: 'https://example.com/ref.mp4',
          mediaType: 'video/mp4',
        },
      ],
      generateAudio: undefined,
      providerOptions: {},
    });
    expect(vid.videos[0]).toMatchObject({
      type: 'binary',
      mediaType: 'video/mp4',
    });
    const startReq = JSON.parse(
      seen.find(
        (s) => s.url === 'https://gw.test/v1/videos' && s.method === 'POST',
      )!.body,
    );
    expect(startReq.frame_images).toEqual([
      {
        type: 'image_url',
        image_url: { url: 'https://example.com/frame.png' },
        frame_type: 'first_frame',
      },
    ]);
    expect(startReq.input_references).toEqual([
      {
        type: 'image_url',
        image_url: { url: 'https://example.com/ref.png' },
      },
      {
        type: 'video_url',
        video_url: { url: 'https://example.com/ref.mp4' },
        media_type: 'video/mp4',
      },
    ]);
    await expect(
      videoModel.doStart({
        prompt: 'conflict',
        n: 1,
        aspectRatio: undefined,
        resolution: undefined,
        duration: undefined,
        fps: undefined,
        seed: undefined,
        image: {
          type: 'file',
          mediaType: 'image/png',
          data: new Uint8Array([1, 2, 3]),
        },
        frameImages: [
          {
            image: { type: 'url', url: 'https://example.com/frame.png' },
            frameType: 'first_frame',
          },
        ],
        inputReferences: undefined,
        generateAudio: undefined,
        providerOptions: {},
      }),
    ).rejects.toBeInstanceOf(InvalidArgumentError);
    await expect(
      videoModel.doStart({
        prompt: 'bad video ref',
        n: 1,
        aspectRatio: undefined,
        resolution: undefined,
        duration: undefined,
        fps: undefined,
        seed: undefined,
        image: undefined,
        frameImages: undefined,
        inputReferences: [
          {
            type: 'url',
            url: 'https://example.com/ref.avi',
            mediaType: 'video/x-msvideo',
          },
        ],
        generateAudio: undefined,
        providerOptions: {},
      }),
    ).rejects.toBeInstanceOf(InvalidArgumentError);
    await expect(
      videoModel.doStatus({ operation: { videoId: 'video_expired' } }),
    ).resolves.toMatchObject({ status: 'error', error: 'job expired' });
    await expect(
      videoModel.doStatus({ operation: { videoId: 'video_poll_500' } }),
    ).rejects.toSatisfy(
      (err: unknown) =>
        APICallError.isInstance(err) && err.isRetryable === true,
    );
    await expect(
      videoModel.doStatus({ operation: { videoId: '..' } }),
    ).rejects.toThrow();

    const startWithHook = await videoModel.doStart({
      prompt: 'hooked',
      n: 1,
      aspectRatio: undefined,
      resolution: undefined,
      duration: undefined,
      fps: undefined,
      seed: undefined,
      image: undefined,
      frameImages: undefined,
      inputReferences: undefined,
      generateAudio: undefined,
      webhookUrl: 'https://hook.example/done',
      providerOptions: {},
    });
    expect(startWithHook.operation).toEqual({ videoId: 'video_abc' });
    const postBodies = seen
      .filter(
        (s) => s.url === 'https://gw.test/v1/videos' && s.method === 'POST',
      )
      .map((s) => JSON.parse(s.body));
    expect(postBodies[1]?.callback_url).toBe('https://hook.example/done');
    expect(postBodies[1]?.webhook_url).toBeUndefined();

    let flakyPosts = 0;
    let flakyStatusHits = 0;
    let flakyContentHits = 0;
    const flakyVideoProvider = createMelara({
      apiKey: 'test',
      baseURL: 'https://gw.test/v1',
      fetch: async (url, init) => {
        const u = String(url);
        if (init?.method === 'POST') {
          flakyPosts += 1;
          return new Response(JSON.stringify({ id: 'video_flaky' }), {
            headers: JSON_HEADERS,
          });
        }
        if (u.endsWith('/video_flaky')) {
          flakyStatusHits += 1;
          if (flakyStatusHits === 1) {
            return new Response(
              JSON.stringify({ error: { message: 'bad gateway' } }),
              { status: 502, headers: JSON_HEADERS },
            );
          }
          return new Response(
            JSON.stringify({ id: 'video_flaky', status: 'completed' }),
            { headers: JSON_HEADERS },
          );
        }
        flakyContentHits += 1;
        if (flakyContentHits === 1) {
          return new Response(JSON.stringify({ error: { message: 'busy' } }), {
            status: 503,
            headers: JSON_HEADERS,
          });
        }
        return new Response(new Uint8Array([7, 8]), {
          headers: { 'content-type': 'video/mp4' },
        });
      },
    });
    const flakyRes = await flakyVideoProvider
      .videoModel('vid-1', { pollIntervalMs: 1, maxPollAttempts: 2 })
      .doGenerate({
        prompt: 'recover',
        n: 1,
        aspectRatio: undefined,
        resolution: undefined,
        duration: undefined,
        fps: undefined,
        seed: undefined,
        image: undefined,
        frameImages: undefined,
        inputReferences: undefined,
        generateAudio: undefined,
        webhookUrl: 'https://hook.example/gen',
        providerOptions: {},
      });
    expect(flakyRes.videos[0]).toMatchObject({ type: 'binary' });
    expect(flakyPosts).toBe(1);
    expect(flakyStatusHits).toBe(3);
    expect(flakyContentHits).toBe(2);

    const always502Provider = createMelara({
      apiKey: 'test',
      baseURL: 'https://gw.test/v1',
      fetch: async (_url, init) => {
        if (init?.method === 'POST') {
          return new Response(JSON.stringify({ id: 'video_502_id' }), {
            headers: JSON_HEADERS,
          });
        }
        return new Response(
          JSON.stringify({ error: { message: 'upstream down' } }),
          { status: 502, headers: JSON_HEADERS },
        );
      },
    });
    await expect(
      always502Provider
        .videoModel('vid-1', { pollIntervalMs: 1, maxPollAttempts: 2 })
        .doGenerate({
          prompt: 'fail-502',
          n: 1,
          aspectRatio: undefined,
          resolution: undefined,
          duration: undefined,
          fps: undefined,
          seed: undefined,
          image: undefined,
          frameImages: undefined,
          inputReferences: undefined,
          generateAudio: undefined,
          providerOptions: {},
        }),
    ).rejects.toSatisfy(
      (err: unknown) =>
        APICallError.isInstance(err) &&
        err.isRetryable === false &&
        err.message.includes('video_502_id') &&
        (err.data as { videoId?: string } | undefined)?.videoId ===
          'video_502_id',
    );

    const failVideoProvider = createMelara({
      apiKey: 'test',
      baseURL: 'https://gw.test/v1',
      fetch: async (url, init) => {
        if (init?.method === 'POST') {
          return new Response(JSON.stringify({ id: 'video_f' }), {
            headers: JSON_HEADERS,
          });
        }
        expect(String(url)).toContain('video_f');
        return new Response(
          JSON.stringify({
            id: 'video_f',
            status: 'failed',
            error: 'provider rejected frame',
          }),
          { headers: JSON_HEADERS },
        );
      },
    });
    await expect(
      failVideoProvider
        .videoModel('vid-1', { pollIntervalMs: 1, maxPollAttempts: 2 })
        .doGenerate({
          prompt: 'fail',
          n: 1,
          aspectRatio: undefined,
          resolution: undefined,
          duration: undefined,
          fps: undefined,
          seed: undefined,
          image: undefined,
          frameImages: undefined,
          inputReferences: undefined,
          generateAudio: undefined,
          providerOptions: {},
        }),
    ).rejects.toSatisfy(
      (err: unknown) =>
        APICallError.isInstance(err) &&
        err.isRetryable === false &&
        err.message.includes('provider rejected frame') &&
        err.message.includes('video_f') &&
        (err.data as { videoId?: string } | undefined)?.videoId === 'video_f',
    );

    const dec = await provider.decisionModel('dec-1').doDecide({
      state: [
        { type: 'text', text: 'check image' },
        { type: 'json', value: { ticket: 9 } },
        {
          type: 'file',
          data: { type: 'url', url: new URL('https://example.com/a.png') },
          mediaType: 'image/png',
        },
        {
          type: 'file',
          data: { type: 'data', data: 'data:image/png;base64,AAEC' },
          mediaType: 'image/png',
        },
      ],
      questions: { ok: { type: 'boolean', instructions: 'valid?' } },
    });
    expect(dec.answers.ok).toEqual({ type: 'boolean', probability: 0.85 });
    const decBody = JSON.parse(
      seen.find((s) => s.url.endsWith('/systemone'))!.body,
    );
    expect(decBody.questions.ok.type).toBe('noul');
    expect(decBody.state).toEqual(['check image', { ticket: 9 }]);
    expect(decBody.images).toEqual([
      'https://example.com/a.png',
      { content_type: 'image/png', base64: 'AAEC' },
    ]);

    const badDecisionProvider = createMelara({
      apiKey: 'test',
      fetch: async () =>
        new Response(
          JSON.stringify({ model: 'd', answers: { ok: { type: 'noul' } } }),
          { headers: JSON_HEADERS },
        ),
    });
    await expect(
      badDecisionProvider.decisionModel('dec-1').doDecide({
        state: [{ type: 'text', text: 'x' }],
        questions: { ok: { type: 'boolean' } },
      }),
    ).rejects.toBeInstanceOf(InvalidResponseDataError);

    const guardedExtModel = provider.extractionModel('ext-1', {
      guardrails: ['strict'],
    });
    await expect(
      guardedExtModel.doExtract({
        state: [{ type: 'text', text: 'sensitive' }],
        fields: { total: { type: 'number' } },
      }),
    ).rejects.toBeInstanceOf(InvalidArgumentError);
    expect(seen.filter((s) => s.url.endsWith('/extractions'))).toHaveLength(0);

    await expect(
      provider.extractionModel('ext-1').doExtract({
        state: [{ type: 'text', text: 'sensitive' }],
        fields: { total: { type: 'number' } },
        providerOptions: { melara: { guardrails: ['pii'] } },
      }),
    ).rejects.toBeInstanceOf(InvalidArgumentError);
    expect(seen.filter((s) => s.url.endsWith('/extractions'))).toHaveLength(0);

    const extModel = provider.extractionModel('ext-1');
    const ext = await extModel.doExtract({
      state: [
        { type: 'text', text: 'Total 42' },
        {
          type: 'file',
          data: { type: 'data', data: 'data:image/png;base64,AAEC' },
          mediaType: 'image/png',
        },
      ],
      fields: { total: { type: 'number' } },
      referenceDate: '2026-12-31',
    });
    expect(ext.answers.total).toMatchObject({
      type: 'number',
      value: 42,
      pNull: 0.05,
    });
    expect(ext.usage).toEqual({ inputTokens: 37, outputTokens: 6 });
    expect(ext.providerMetadata?.melara).toEqual({
      usage: {
        cost: 0.01,
        stateTokens: 20,
        imageTokens: 12,
        schemaTokens: 5,
        passes: 2,
      },
    });
    expect(ext.warnings).toHaveLength(0);
    const extBody = JSON.parse(
      seen.find((s) => s.url.endsWith('/extractions'))!.body,
    );
    expect(extBody.guardrails).toBeUndefined();
    expect(extBody.state).toContain('asset_0');
    expect(extBody.assets.asset_0).toEqual({
      format: 'png',
      data_base64: 'AAEC',
    });
    await expect(
      extModel.doExtract({
        state: [
          {
            type: 'file',
            data: { type: 'data', data: 'bad base64' },
            mediaType: 'image/png',
          },
        ],
        fields: { total: { type: 'number' } },
      }),
    ).rejects.toThrow();
  });
});
