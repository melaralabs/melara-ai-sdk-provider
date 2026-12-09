import type { ModelMessage } from 'ai';

import { createTestServer } from '@ai-sdk/test-server';
import { streamText } from 'ai';
import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from 'vitest';
import { DEFAULT_BASE_URL } from '../defaults';
import { createMelara } from '../provider';

// Add type assertions for the mocked classes
const TEST_MESSAGES: ModelMessage[] = [
  { role: 'user', content: [{ type: 'text', text: 'Hello' }] },
];

describe('providerOptions', () => {
  const server = createTestServer({
    [`${DEFAULT_BASE_URL}/chat/completions`]: {
      response: {
        type: 'stream-chunks',
        chunks: [],
      },
    },
  });

  beforeAll(() => server.server.start());
  afterEach(() => server.server.reset());
  afterAll(() => server.server.stop());

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('should set providerOptions melara to extra body', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
    });
    const model = melara('anthropic/claude-3.7-sonnet');

    await streamText({
      model: model,
      messages: TEST_MESSAGES,
      providerOptions: {
        melara: {
          reasoning: {
            max_tokens: 1000,
          },
        },
      },
    }).consumeStream();

    expect(await server.calls[0]?.requestBodyJson).toStrictEqual({
      messages: [
        {
          content: 'Hello',
          role: 'user',
        },
      ],
      reasoning: {
        max_tokens: 1000,
      },
      model: 'anthropic/claude-3.7-sonnet',
      stream: true,
      stream_options: {
        include_usage: true,
      },
    });
  });

  it('should pass effort xhigh to API body', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
    });
    const model = melara('openai/o3');

    await streamText({
      model: model,
      messages: TEST_MESSAGES,
      providerOptions: {
        melara: {
          reasoning: {
            effort: 'xhigh',
          },
        },
      },
    }).consumeStream();

    expect(await server.calls[0]?.requestBodyJson).toStrictEqual({
      messages: [
        {
          content: 'Hello',
          role: 'user',
        },
      ],
      reasoning: {
        effort: 'xhigh',
      },
      model: 'openai/o3',
      stream: true,
      stream_options: {
        include_usage: true,
      },
    });
  });

  it('should pass effort minimal to API body', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
    });
    const model = melara('openai/o3');

    await streamText({
      model: model,
      messages: TEST_MESSAGES,
      providerOptions: {
        melara: {
          reasoning: {
            effort: 'minimal',
          },
        },
      },
    }).consumeStream();

    expect(await server.calls[0]?.requestBodyJson).toStrictEqual({
      messages: [
        {
          content: 'Hello',
          role: 'user',
        },
      ],
      reasoning: {
        effort: 'minimal',
      },
      model: 'openai/o3',
      stream: true,
      stream_options: {
        include_usage: true,
      },
    });
  });

  it('should set X-Melara-App-Name header when appName is provided', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
      appName: 'My Test App',
    });
    const model = melara('openai/gpt-4o');
    await streamText({ model, messages: TEST_MESSAGES }).consumeStream();
    const headers = server.calls[0]?.requestHeaders;
    expect(headers?.['x-melara-app-name']).toBe('My Test App');
  });

  it('should set X-Melara-App-Url header when appUrl is provided', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
      appUrl: 'https://myapp.example.com',
    });
    const model = melara('openai/gpt-4o');
    await streamText({ model, messages: TEST_MESSAGES }).consumeStream();
    const headers = server.calls[0]?.requestHeaders;
    expect(headers?.['x-melara-app-url']).toBe('https://myapp.example.com');
  });

  it('should set both X-Melara-App-Name and X-Melara-App-Url headers when appName and appUrl are provided', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
      appName: 'My Test App',
      appUrl: 'https://myapp.example.com',
    });
    const model = melara('openai/gpt-4o');
    await streamText({ model, messages: TEST_MESSAGES }).consumeStream();
    const headers = server.calls[0]?.requestHeaders;
    expect(headers?.['x-melara-app-name']).toBe('My Test App');
    expect(headers?.['x-melara-app-url']).toBe('https://myapp.example.com');
  });

  it('should allow custom headers to override appName and appUrl', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
      appName: 'Original App',
      appUrl: 'https://original.example.com',
      headers: {
        'X-Melara-App-Name': 'Override App',
        'X-Melara-App-Url': 'https://override.example.com',
      },
    });
    const model = melara('openai/gpt-4o');
    await streamText({ model, messages: TEST_MESSAGES }).consumeStream();
    const headers = server.calls[0]?.requestHeaders;
    expect(headers?.['x-melara-app-name']).toBe('Override App');
    expect(headers?.['x-melara-app-url']).toBe('https://override.example.com');
  });

  it('should not set X-Melara-App-Name or X-Melara-App-Url headers when appName and appUrl are not provided', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
    });
    const model = melara('openai/gpt-4o');
    await streamText({ model, messages: TEST_MESSAGES }).consumeStream();
    const headers = server.calls[0]?.requestHeaders;
    expect(headers?.['x-melara-app-name']).toBeUndefined();
    expect(headers?.['x-melara-app-url']).toBeUndefined();
  });

  it('should pass effort none to API body', async () => {
    const melara = createMelara({
      apiKey: 'placeholder',
    });
    const model = melara('openai/o3');

    await streamText({
      model: model,
      messages: TEST_MESSAGES,
      providerOptions: {
        melara: {
          reasoning: {
            effort: 'none',
          },
        },
      },
    }).consumeStream();

    expect(await server.calls[0]?.requestBodyJson).toStrictEqual({
      messages: [
        {
          content: 'Hello',
          role: 'user',
        },
      ],
      reasoning: {
        effort: 'none',
      },
      model: 'openai/o3',
      stream: true,
      stream_options: {
        include_usage: true,
      },
    });
  });
});
