# Melara для AI SDK

[English](https://github.com/melaralabs/melara-ai-sdk-provider/blob/main/README.md) | Русский

Пакет подключает [AI SDK](https://ai-sdk.dev) к Melara API: чат, Responses API, эмбеддинги, генерацию изображений, синтез и распознавание речи, realtime-сессии и офлайн-тестирование. Требуются AI SDK 7 и Node.js 22+; поставляется в формате ESM.

```bash
npm install @melara/ai-sdk-provider ai
```

## Быстрый старт

Укажите ваш ключ в переменной `MELARA_API_KEY`, затем:

```ts
import { createMelara, melara } from '@melara/ai-sdk-provider';
import { generateText, embed, generateImage } from 'ai';

const client = createMelara({
  appName: 'Example app',
  appUrl: 'https://example.com',
});

const answer = await generateText({
  model: client('your-chat-model-id'),
  prompt: 'Привет',
});

const vector = await embed({
  model: melara.textEmbeddingModel('your-embedding-model-id'),
  value: 'Привет',
});

const image = await generateImage({
  model: client.imageModel('your-image-model-id'),
  prompt: 'Дерево',
});
```

## Конфигурация

По умолчанию пакет обращается к API Melara. Чтобы задать другой базовый URL, передайте `baseURL` или установите `MELARA_BASE_URL` (включая `/v1`). Явно переданные `apiKey` и `baseURL` имеют приоритет над переменными окружения.

`appName` и `appUrl` идентифицируют приложение в каждом запросе (`X-Melara-App-Name` и `X-Melara-App-Url`). Также поддерживаются собственный `fetch`, дополнительные заголовки и `AbortSignal`.

## Модели

- `melara(modelId)`, `melara.languageModel(modelId)` и `melara.chat(modelId)` возвращают модель чата.
- `melara.responses(modelId)` возвращает модель Responses API (`/v1/responses`) с `store: false` по умолчанию, структурированным выводом (`text.format`), серверными инструментами, ссылками на источники и запросами подтверждения MCP.
- `client.textEmbeddingModel(modelId)` возвращает модель эмбеддингов.
- `client.imageModel(modelId)` возвращает модель генерации изображений. Изображения возвращаются в base64 или по URL (пакет скачивает их автоматически). Указывайте `extraBody.response_format`, только если модель его поддерживает.
- `client.speechModel(modelId)` преобразует текст в речь.
- `client.transcriptionModel(modelId)` преобразует аудио в текст (файл загружается через multipart). Дополнительные параметры (`language`, `diarize`, `keyterms`, `timestamp_granularities`) передаются в `providerOptions.melara`.

Параметр `reasoning` и флаг `strict` у инструментов передаются в API. Примеры входных данных инструментов не отправляются и вызывают предупреждение.

Редактирование изображений, устаревшие текстовые completions и видео недоступны.

И `melara`, и `createMelara()` по умолчанию используют `compatibility: 'strict'` и возвращают статистику токенов в стриминге. Укажите `compatibility: 'compatible'`, если нужно не передавать `stream_options`. Ответы сохраняют заголовки и передают дополнительные метаданные в `providerMetadata.melara`. Параметры вызова задаются в `providerOptions.melara`.

## Гардрейлы

Указывайте имена сохраненных гардрейлов в настройках модели (`guardrails`) или на конкретном вызове (`providerOptions.melara.guardrails`) для чата, эмбеддингов, изображений, синтеза и распознавания речи. Имена складываются: они дополняют правила ключа и рабочего пространства, и вызов не может отключить правило модели или клиента. В транскрибации действуют правила моделей, маршрутизации, приватности и лимитов; аудио и расшифровка не фильтруются. В realtime-сессиях действуют правила ключа и рабочего пространства. Управляйте гардрейлами через `@melara/sdk`.

## Нулевое хранение данных (ZDR)

Передайте `{ provider: { zdr: true } }` в настройках модели, чтобы запросить режим нулевого хранения данных для чата, эмбеддингов и изображений. Поддержка режима зависит от выбранной модели.

## Realtime

`melara.experimental_realtime(modelId)` предоставляет экспериментальную realtime-модель. В серверном маршруте вызовите `melara.experimental_realtime.getToken({ model })`: метод вернет короткоживущий секрет и WebSocket-адрес для браузера, не раскрывая ваш API-ключ.

## Ошибки

`MelaraAPIError` наследует `APICallError` из AI SDK и сохраняет код ошибки Melara (`code`), HTTP-статус, заголовки и тело ответа.

```ts
import { MelaraAPIError } from '@melara/ai-sdk-provider';

try {
  await generateText({ model: melara('your-chat-model-id'), prompt: 'Привет' });
} catch (error) {
  if (error instanceof MelaraAPIError && error.code === 'no_credits') {
    // Покажите пользователю собственное сообщение о балансе.
  }
}
```

Детали ошибок предназначены для разработчиков, не для показа конечным пользователям.

AI SDK управляет графиком повторов (`maxRetries`, по умолчанию 2), а этот пакет решает, что можно повторять: 429, 500, 502 и 503 (если ответ не окончательный и задержка не превышает 5 секунд), а также обрыв до отправки запроса. Остальные статусы, таймауты и разрывы после отправки не повторяются.

Если поток обрывается посреди вызова инструмента, генерация завершается ошибкой и инструмент не запускается.

## Офлайн-тестирование

Импортируйте `@melara/ai-sdk-provider/testing` для детерминированного тестирования без сети: `createMockMelara`, `createMockLanguageModel`, `createMockChatTransport` (`ChatTransport` для `useChat`) и пресеты ошибок `melaraErrorPresets` (`noCredits`, `guardrailBlocked`, `rateLimitExceeded`).

```ts
import { createMockMelara } from '@melara/ai-sdk-provider/testing';
import { generateText } from 'ai';

const mock = createMockMelara({
  turns: [{ text: 'Детерминированный ответ', usage: { inputTokens: 8, outputTokens: 4 } }],
});
const result = await generateText({ model: mock('test-model'), prompt: 'Привет' });
```

## Лицензия

Apache-2.0
