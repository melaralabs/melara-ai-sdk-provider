import type {
  EmbeddingModelV4,
  ImageModelV4,
  JSONObject,
  LanguageModelV4,
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4FinishReason,
  LanguageModelV4StreamPart,
  LanguageModelV4Usage,
  SharedV4ProviderMetadata,
} from '@ai-sdk/provider';
import type { ChatTransport, UIMessage, UIMessageChunk } from 'ai';

import messages from '../locales/en.json';
import { MelaraAPIError } from '../schemas/error-response';
import { createFinishReason } from '../utils/map-finish-reason';

export type MockToolCallSpec = {
  toolCallId?: string;
  toolName: string;
  input: Record<string, unknown> | string;
  providerExecuted?: boolean;
  requiresApproval?: boolean;
  approvalId?: string;
};

export type MockSourceSpec =
  | {
      sourceType: 'url';
      id?: string;
      url: string;
      title?: string;
    }
  | {
      sourceType: 'document';
      id?: string;
      mediaType: string;
      title: string;
      filename?: string;
    };

export type MockLanguageModelTurn = {
  text?: string;
  textChunks?: string[];
  reasoning?: string;
  reasoningChunks?: string[];
  toolCalls?: MockToolCallSpec[];
  sources?: MockSourceSpec[];
  finishReason?: LanguageModelV4FinishReason['unified'];
  usage?: {
    inputTokens?: number;
    outputTokens?: number;
    cacheReadTokens?: number;
    reasoningTokens?: number;
    cost?: number;
  };
  provider?: string;
  zdr?: boolean;
  error?: Error;
  streamError?: Error;
  chunkDelayMs?: number;
};

export type MockLanguageModelCallRecord = {
  modelId: string;
  mode: 'generate' | 'stream';
  options: LanguageModelV4CallOptions;
};

export interface MockMelaraLanguageModel extends LanguageModelV4 {
  readonly calls: MockLanguageModelCallRecord[];
  reset(): void;
}

export const melaraErrorPresets = {
  noCredits(url = 'https://api.melara.example/v1/chat/completions') {
    return new MelaraAPIError({
      message: messages.errors.no_credits,
      url,
      requestBodyValues: {},
      statusCode: 402,
      data: {
        error: { code: 'no_credits', message: messages.errors.no_credits },
      },
    });
  },
  guardrailBlocked(
    guardrail = 'default-policy',
    url = 'https://api.melara.example/v1/chat/completions',
  ) {
    return new MelaraAPIError({
      message: messages.errors.guardrailBlocked,
      url,
      requestBodyValues: {},
      statusCode: 403,
      data: {
        error: {
          code: 'guardrail_blocked',
          message: messages.errors.guardrailBlocked,
          metadata: { guardrail },
        },
      },
    });
  },
  rateLimitExceeded(url = 'https://api.melara.example/v1/chat/completions') {
    return new MelaraAPIError({
      message: messages.errors.rate_limit_exceeded,
      url,
      requestBodyValues: {},
      statusCode: 429,
      isRetryable: true,
      data: {
        error: {
          code: 'rate_limit_exceeded',
          message: messages.errors.rate_limit_exceeded,
        },
      },
    });
  },
};

export function createMockLanguageModel(options: {
  modelId?: string;
  turns: Array<
    | MockLanguageModelTurn
    | ((
        call: LanguageModelV4CallOptions,
        index: number,
      ) => MockLanguageModelTurn)
  >;
  idPrefix?: string;
  repeatLast?: boolean;
}): MockMelaraLanguageModel {
  const modelId = options.modelId ?? 'melara/test-model';
  const idPrefix = options.idPrefix ?? 'melara_test';
  const calls: MockLanguageModelCallRecord[] = [];
  let cursor = 0;
  let idCounter = 0;

  const nextId = (kind: string) => {
    idCounter += 1;
    return `${idPrefix}_${kind}_${idCounter}`;
  };

  const resolveTurn = (
    callOptions: LanguageModelV4CallOptions,
  ): MockLanguageModelTurn => {
    const index = cursor;
    const raw =
      index < options.turns.length
        ? options.turns[index]
        : options.repeatLast && options.turns.length > 0
          ? options.turns[options.turns.length - 1]
          : undefined;
    if (!raw) {
      throw new Error(
        messages.errors.noScriptedResponse.replace('{model}', modelId),
      );
    }
    cursor += 1;
    return typeof raw === 'function' ? raw(callOptions, index) : raw;
  };

  const toUsage = (
    turn: MockLanguageModelTurn,
  ): { usage: LanguageModelV4Usage; melaraMeta: JSONObject } => {
    const input = turn.usage?.inputTokens ?? 10;
    const output = turn.usage?.outputTokens ?? 20;
    const cacheRead = turn.usage?.cacheReadTokens ?? 0;
    const reasoning = turn.usage?.reasoningTokens ?? 0;
    const usage: LanguageModelV4Usage = {
      inputTokens: {
        total: input,
        noCache: Math.max(0, input - cacheRead),
        cacheRead,
        cacheWrite: undefined,
      },
      outputTokens: {
        total: output,
        text: Math.max(0, output - reasoning),
        reasoning,
      },
      raw: {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: input + output,
      },
    };
    const melaraMeta: JSONObject = {
      provider: turn.provider ?? 'melara-mock',
      ...(turn.zdr !== undefined ? { zdr: turn.zdr } : {}),
      usage: {
        promptTokens: input,
        completionTokens: output,
        totalTokens: input + output,
        ...(turn.usage?.cost !== undefined ? { cost: turn.usage.cost } : {}),
      },
    };
    return { usage, melaraMeta };
  };

  return {
    specificationVersion: 'v4' as const,
    provider: 'melara',
    modelId,
    supportedUrls: {},
    calls,

    reset() {
      cursor = 0;
      idCounter = 0;
      calls.length = 0;
    },

    async doGenerate(callOptions) {
      calls.push({ modelId, mode: 'generate', options: callOptions });
      const turn = resolveTurn(callOptions);
      if (turn.error) {
        throw turn.error;
      }

      const content: Array<LanguageModelV4Content> = [];
      const reasoningText =
        turn.reasoning ?? turn.reasoningChunks?.join('') ?? '';
      if (reasoningText) {
        content.push({ type: 'reasoning', text: reasoningText });
      }
      const text = turn.text ?? turn.textChunks?.join('') ?? '';
      if (text) {
        content.push({ type: 'text', text });
      }
      for (const source of turn.sources ?? []) {
        if (source.sourceType === 'url') {
          content.push({
            type: 'source',
            sourceType: 'url',
            id: source.id ?? nextId('src'),
            url: source.url,
            title: source.title ?? '',
          });
        } else {
          content.push({
            type: 'source',
            sourceType: 'document',
            id: source.id ?? nextId('doc'),
            mediaType: source.mediaType,
            title: source.title,
            ...(source.filename ? { filename: source.filename } : {}),
          });
        }
      }
      for (const tc of turn.toolCalls ?? []) {
        const toolCallId = tc.toolCallId ?? nextId('call');
        content.push({
          type: 'tool-call',
          toolCallId,
          toolName: tc.toolName,
          input:
            typeof tc.input === 'string' ? tc.input : JSON.stringify(tc.input),
          ...(tc.providerExecuted ? { providerExecuted: true } : {}),
        });
        if (tc.requiresApproval) {
          content.push({
            type: 'tool-approval-request',
            approvalId: tc.approvalId ?? nextId('approval'),
            toolCallId,
          });
        }
      }

      const { usage, melaraMeta } = toUsage(turn);
      const unified =
        turn.finishReason ??
        ((turn.toolCalls?.length ?? 0) > 0 ? 'tool-calls' : 'stop');

      return {
        content,
        finishReason: createFinishReason(unified),
        usage,
        warnings: [],
        providerMetadata: { melara: melaraMeta } as SharedV4ProviderMetadata,
        response: {
          id: nextId('resp'),
          modelId,
        },
      };
    },

    async doStream(callOptions) {
      calls.push({ modelId, mode: 'stream', options: callOptions });
      const turn = resolveTurn(callOptions);
      if (turn.error) {
        throw turn.error;
      }

      const { usage, melaraMeta } = toUsage(turn);
      const delayMs = turn.chunkDelayMs ?? 0;
      const unified =
        turn.finishReason ??
        (turn.streamError
          ? 'error'
          : (turn.toolCalls?.length ?? 0) > 0
            ? 'tool-calls'
            : 'stop');

      const parts: LanguageModelV4StreamPart[] = [
        { type: 'stream-start', warnings: [] },
        { type: 'response-metadata', id: nextId('resp'), modelId },
      ];

      const reasoningChunks =
        turn.reasoningChunks ?? (turn.reasoning ? [turn.reasoning] : []);
      if (reasoningChunks.length > 0) {
        const reasoningId = nextId('reasoning');
        parts.push({ type: 'reasoning-start', id: reasoningId });
        for (const delta of reasoningChunks) {
          parts.push({ type: 'reasoning-delta', id: reasoningId, delta });
        }
        parts.push({ type: 'reasoning-end', id: reasoningId });
      }

      const textChunks = turn.textChunks ?? (turn.text ? [turn.text] : []);
      if (textChunks.length > 0) {
        const textId = nextId('text');
        parts.push({ type: 'text-start', id: textId });
        for (const delta of textChunks) {
          parts.push({ type: 'text-delta', id: textId, delta });
        }
        parts.push({ type: 'text-end', id: textId });
      }

      for (const source of turn.sources ?? []) {
        if (source.sourceType === 'url') {
          parts.push({
            type: 'source',
            sourceType: 'url',
            id: source.id ?? nextId('src'),
            url: source.url,
            title: source.title ?? '',
          });
        } else {
          parts.push({
            type: 'source',
            sourceType: 'document',
            id: source.id ?? nextId('doc'),
            mediaType: source.mediaType,
            title: source.title,
            ...(source.filename ? { filename: source.filename } : {}),
          });
        }
      }

      for (const tc of turn.toolCalls ?? []) {
        const toolCallId = tc.toolCallId ?? nextId('call');
        const input =
          typeof tc.input === 'string' ? tc.input : JSON.stringify(tc.input);
        parts.push({
          type: 'tool-input-start',
          id: toolCallId,
          toolName: tc.toolName,
        });
        parts.push({
          type: 'tool-input-delta',
          id: toolCallId,
          delta: input,
        });
        parts.push({ type: 'tool-input-end', id: toolCallId });
        parts.push({
          type: 'tool-call',
          toolCallId,
          toolName: tc.toolName,
          input,
          ...(tc.providerExecuted ? { providerExecuted: true } : {}),
        });
        if (tc.requiresApproval) {
          parts.push({
            type: 'tool-approval-request',
            approvalId: tc.approvalId ?? nextId('approval'),
            toolCallId,
          });
        }
      }

      if (turn.streamError) {
        parts.push({ type: 'error', error: turn.streamError });
      }

      parts.push({
        type: 'finish',
        finishReason: createFinishReason(unified),
        usage,
        providerMetadata: { melara: melaraMeta } as SharedV4ProviderMetadata,
      });

      let cancelled = false;
      const stream = new ReadableStream<LanguageModelV4StreamPart>({
        async start(controller) {
          for (const part of parts) {
            if (cancelled) {
              return;
            }
            if (callOptions.abortSignal?.aborted) {
              controller.error(
                callOptions.abortSignal.reason ??
                  new Error(messages.errors.aborted),
              );
              return;
            }
            if (delayMs > 0) {
              await new Promise((resolve) => setTimeout(resolve, delayMs));
            }
            if (cancelled) {
              return;
            }
            controller.enqueue(part);
          }
          if (!cancelled) {
            controller.close();
          }
        },
        cancel() {
          cancelled = true;
        },
      });

      return { stream, warnings: [] };
    },
  };
}

export function createMockMelara(options: {
  turns: Array<
    | MockLanguageModelTurn
    | ((
        call: LanguageModelV4CallOptions,
        index: number,
      ) => MockLanguageModelTurn)
  >;
  embeddings?: number[][];
  images?: string[];
  repeatLast?: boolean;
}) {
  const sharedCalls: MockLanguageModelCallRecord[] = [];
  let cursor = 0;

  const createModel = (modelId: string): MockMelaraLanguageModel => {
    const model = createMockLanguageModel({
      modelId,
      repeatLast: true,
      turns: [
        (callOptions) => {
          const idx = cursor;
          const spec =
            idx < options.turns.length
              ? options.turns[idx]
              : options.repeatLast && options.turns.length > 0
                ? options.turns[options.turns.length - 1]
                : undefined;
          if (!spec) {
            throw new Error(
              messages.errors.noScriptedResponse.replace('{model}', modelId),
            );
          }
          cursor += 1;
          return typeof spec === 'function' ? spec(callOptions, idx) : spec;
        },
      ],
    });
    const origGenerate = model.doGenerate.bind(model);
    const origStream = model.doStream.bind(model);
    model.doGenerate = async (callOptions) => {
      sharedCalls.push({ modelId, mode: 'generate', options: callOptions });
      return origGenerate(callOptions);
    };
    model.doStream = async (callOptions) => {
      sharedCalls.push({ modelId, mode: 'stream', options: callOptions });
      return origStream(callOptions);
    };
    return model;
  };

  const embeddingModel = (modelId: string): EmbeddingModelV4 => ({
    specificationVersion: 'v4' as const,
    provider: 'melara',
    modelId,
    maxEmbeddingsPerCall: undefined,
    supportsParallelCalls: true,
    async doEmbed({ values }) {
      const embeddings = values.map(
        (_, i) => options.embeddings?.[i] ?? [0.1, 0.2, 0.3],
      );
      return {
        embeddings,
        usage: { tokens: values.length * 4 },
        warnings: [],
      };
    },
  });

  const imageModel = (modelId: string): ImageModelV4 => ({
    specificationVersion: 'v4' as const,
    provider: 'melara',
    modelId,
    maxImagesPerCall: 4,
    async doGenerate({ n }) {
      const images = Array.from(
        { length: n },
        (_, i) => options.images?.[i] ?? 'aGVsbG8=',
      );
      return {
        images,
        warnings: [],
        response: {
          timestamp: new Date(0),
          modelId,
          headers: undefined,
        },
      };
    },
  });

  const provider = (modelId: string) => createModel(modelId);
  provider.specificationVersion = 'v4' as const;
  provider.languageModel = createModel;
  provider.chat = createModel;
  provider.responses = createModel;
  provider.embeddingModel = embeddingModel;
  provider.textEmbeddingModel = embeddingModel;
  provider.imageModel = imageModel;
  provider.calls = sharedCalls;
  provider.reset = () => {
    cursor = 0;
    sharedCalls.length = 0;
  };
  return provider;
}

export type MockChatTransportStep<UI_MESSAGE extends UIMessage = UIMessage> =
  | MockLanguageModelTurn
  | ((options: {
      messages: UI_MESSAGE[];
      trigger: 'submit-message' | 'regenerate-message';
      chatId: string;
    }) => MockLanguageModelTurn);

export function createMockChatTransport<
  UI_MESSAGE extends UIMessage = UIMessage,
>(options: {
  steps: MockChatTransportStep<UI_MESSAGE>[];
  idPrefix?: string;
  chunkDelayMs?: number;
  repeatLast?: boolean;
}): ChatTransport<UI_MESSAGE> & {
  readonly requests: Array<{
    trigger: 'submit-message' | 'regenerate-message';
    chatId: string;
    messages: UI_MESSAGE[];
  }>;
  reset(): void;
} {
  const idPrefix = options.idPrefix ?? 'melara_ui';
  const requests: Array<{
    trigger: 'submit-message' | 'regenerate-message';
    chatId: string;
    messages: UI_MESSAGE[];
  }> = [];
  let cursor = 0;
  let idCounter = 0;

  const nextId = (kind: string) => {
    idCounter += 1;
    return `${idPrefix}_${kind}_${idCounter}`;
  };

  return {
    requests,

    reset() {
      cursor = 0;
      idCounter = 0;
      requests.length = 0;
    },

    async sendMessages({ trigger, chatId, messages: uiMessages, abortSignal }) {
      requests.push({ trigger, chatId, messages: uiMessages });
      const idx = cursor;
      const spec =
        idx < options.steps.length
          ? options.steps[idx]
          : options.repeatLast && options.steps.length > 0
            ? options.steps[options.steps.length - 1]
            : undefined;
      if (!spec) {
        throw new Error(
          messages.errors.noScriptedResponse.replace('{model}', chatId),
        );
      }
      cursor += 1;
      const turn =
        typeof spec === 'function'
          ? spec({ messages: uiMessages, trigger, chatId })
          : spec;

      if (turn.error) {
        throw turn.error;
      }

      const chunks: UIMessageChunk[] = [
        { type: 'start', messageId: nextId('msg') },
        { type: 'start-step' },
      ];

      const reasoningChunks =
        turn.reasoningChunks ?? (turn.reasoning ? [turn.reasoning] : []);
      if (reasoningChunks.length > 0) {
        const id = nextId('reasoning');
        chunks.push({ type: 'reasoning-start', id });
        for (const delta of reasoningChunks) {
          chunks.push({ type: 'reasoning-delta', id, delta });
        }
        chunks.push({ type: 'reasoning-end', id });
      }

      const textChunks = turn.textChunks ?? (turn.text ? [turn.text] : []);
      if (textChunks.length > 0) {
        const id = nextId('text');
        chunks.push({ type: 'text-start', id });
        for (const delta of textChunks) {
          chunks.push({ type: 'text-delta', id, delta });
        }
        chunks.push({ type: 'text-end', id });
      }

      for (const source of turn.sources ?? []) {
        if (source.sourceType === 'url') {
          chunks.push({
            type: 'source-url',
            sourceId: source.id ?? nextId('src'),
            url: source.url,
            title: source.title,
          });
        } else {
          chunks.push({
            type: 'source-document',
            sourceId: source.id ?? nextId('doc'),
            mediaType: source.mediaType,
            title: source.title,
            filename: source.filename,
          });
        }
      }

      for (const tc of turn.toolCalls ?? []) {
        const toolCallId = tc.toolCallId ?? nextId('call');
        const inputText =
          typeof tc.input === 'string' ? tc.input : JSON.stringify(tc.input);
        chunks.push({
          type: 'tool-input-start',
          toolCallId,
          toolName: tc.toolName,
          ...(tc.providerExecuted ? { providerExecuted: true } : {}),
        });
        chunks.push({
          type: 'tool-input-delta',
          toolCallId,
          inputTextDelta: inputText,
        });
        chunks.push({
          type: 'tool-input-available',
          toolCallId,
          toolName: tc.toolName,
          input:
            typeof tc.input === 'string' ? safeJsonParse(tc.input) : tc.input,
          ...(tc.providerExecuted ? { providerExecuted: true } : {}),
        });
        if (tc.requiresApproval) {
          chunks.push({
            type: 'tool-approval-request',
            approvalId: tc.approvalId ?? nextId('approval'),
            toolCallId,
          });
        }
      }

      if (turn.streamError) {
        chunks.push({ type: 'error', errorText: turn.streamError.message });
      }

      chunks.push({ type: 'finish-step' });
      chunks.push({
        type: 'finish',
        finishReason:
          turn.finishReason ??
          (turn.streamError
            ? 'error'
            : (turn.toolCalls?.length ?? 0) > 0
              ? 'tool-calls'
              : 'stop'),
      });

      const delayMs = turn.chunkDelayMs ?? options.chunkDelayMs ?? 0;

      let cancelled = false;
      return new ReadableStream<UIMessageChunk>({
        async start(controller) {
          for (const chunk of chunks) {
            if (cancelled) {
              return;
            }
            if (abortSignal?.aborted) {
              controller.enqueue({ type: 'abort' });
              controller.close();
              return;
            }
            if (delayMs > 0) {
              await new Promise((resolve) => setTimeout(resolve, delayMs));
            }
            if (cancelled) {
              return;
            }
            controller.enqueue(chunk);
          }
          if (!cancelled) {
            controller.close();
          }
        },
        cancel() {
          cancelled = true;
        },
      });
    },

    async reconnectToStream() {
      return null;
    },
  };
}

function safeJsonParse(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}
