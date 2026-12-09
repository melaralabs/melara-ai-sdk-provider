# Melara for the AI SDK

English | [Русский](https://github.com/melaralabs/melara-ai-sdk-provider/blob/main/README.ru.md)

This package connects the [AI SDK](https://ai-sdk.dev) to the Melara API: chat, responses, embeddings, image generation, speech, transcription, realtime sessions and offline testing helpers. It requires AI SDK 7 and Node.js 22 or newer, and ships as ESM.

```bash
npm install @melara/ai-sdk-provider ai
```

## Quick start

Set `MELARA_API_KEY` to your API key, then:

```ts
import { createMelara, melara } from '@melara/ai-sdk-provider';
import { generateText, embed, generateImage } from 'ai';

const provider = createMelara({
  appName: 'Example app',
  appUrl: 'https://example.com',
});

const answer = await generateText({
  model: provider('your-chat-model-id'),
  prompt: 'Hello',
});

const vector = await embed({
  model: melara.textEmbeddingModel('your-embedding-model-id'),
  value: 'Hello',
});

const image = await generateImage({
  model: provider.imageModel('your-image-model-id'),
  prompt: 'A tree',
});
```

## Configuration

The provider calls Melara's API by default. To use another base URL, set the `baseURL` option or the `MELARA_BASE_URL` environment variable, including `/v1`. The `apiKey` and `baseURL` options take precedence over the environment.

`appName` and `appUrl` identify your app on every request (sent as `X-Melara-App-Name` and `X-Melara-App-Url`). You can also pass a custom `fetch`, extra headers and abort signals.

## Models

- `melara(modelId)`, `melara.languageModel(modelId)` and `melara.chat(modelId)` return a chat completions model.
- `melara.responses(modelId)` returns a Responses API (`/v1/responses`) language model with `store: false` by default, structured outputs (`text.format`), server tools, document citations, and MCP approval requests.
- `provider.textEmbeddingModel(modelId)` returns an embedding model.
- `provider.imageModel(modelId)` returns an image model. Images come back as base64 or as a URL, which the provider downloads for you. Set `extraBody.response_format` only when your model supports it.

- `provider.speechModel(modelId)` turns text into audio.
- `provider.transcriptionModel(modelId)` turns audio into text. The audio is uploaded as a file. Per-call fields such as `language`, `diarize`, `keyterms` and `timestamp_granularities` go in `providerOptions.melara`.

The AI SDK's `reasoning` option and a tool's `strict` flag are sent. Tool input examples are not, and the call returns a warning.

Image editing, legacy text completions and video are not available.

Both the default `melara` instance and `createMelara()` default to `compatibility: 'strict'` and report token usage while streaming. Set `compatibility: 'compatible'` if you need to omit `stream_options`. Responses keep their headers and expose extra details under `providerMetadata.melara`. Per-call options go in `providerOptions.melara`.

## Guardrails

Name guardrails saved in your workspace in a model's `guardrails` setting, or per call in `providerOptions.melara.guardrails`, on chat, embeddings, images, speech and transcription. The names add up: they come on top of your key and workspace rules, and one call cannot lift a rule set on the model or in `createMelara`. On transcription their model, routing, privacy and spending rules apply; the audio and the transcript are not checked for content. Realtime sessions take no names; your key and workspace rules still apply there. Manage the guardrails themselves with `@melara/sdk`.

## Zero data retention

Pass `{ provider: { zdr: true } }` as model settings to ask for zero data retention on chat, embeddings and images. Whether a request can be served with zero data retention depends on the model you choose.

## Realtime

`melara.experimental_realtime(modelId)` is an experimental realtime model. In a server route, call `melara.experimental_realtime.getToken({ model })`: it returns a short-lived client secret and the WebSocket address for the browser session, so your API key stays on the server.

## Errors

`MelaraAPIError` extends the AI SDK's `APICallError` and keeps the Melara error `code`, the HTTP status, the response headers and the error data.

```ts
import { MelaraAPIError } from '@melara/ai-sdk-provider';

try {
  await generateText({ model: melara('your-chat-model-id'), prompt: 'Hello' });
} catch (error) {
  if (error instanceof MelaraAPIError && error.code === 'no_credits') {
    // Show your app's own message about credits.
  }
}
```

Error details are meant for developers, not for display to end users.

The AI SDK times the retries (`maxRetries`, 2 by default) and this package decides what may be retried: 429, 500, 502 and 503, unless the answer is final, asks for a wait over 5 seconds or breaks off, and a connection that never got through. Every other status, a timeout, and a connection dropped after the request was sent are sent once.

A stream that ends in the middle of a tool call finishes with `error`, and that tool is not run.

## Offline testing

Import `@melara/ai-sdk-provider/testing` for deterministic, zero-network testing with `createMockMelara`, `createMockLanguageModel`, `createMockChatTransport` (an AI SDK `ChatTransport` for `useChat`), and `melaraErrorPresets` (`noCredits`, `guardrailBlocked`, `rateLimitExceeded`).

```ts
import { createMockMelara } from '@melara/ai-sdk-provider/testing';
import { generateText } from 'ai';

const mock = createMockMelara({
  turns: [{ text: 'Deterministic reply', usage: { inputTokens: 8, outputTokens: 4 } }],
});
const result = await generateText({ model: mock('test-model'), prompt: 'Hi' });
```

## License

Apache-2.0
