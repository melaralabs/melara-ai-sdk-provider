import type {
  JSONObject,
  LanguageModelV4,
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4FinishReason,
  LanguageModelV4ProviderTool,
  LanguageModelV4ResponseMetadata,
  LanguageModelV4StreamPart,
  LanguageModelV4Usage,
  SharedV4Headers,
  SharedV4Warning,
} from '@ai-sdk/provider';
import type { ParseResult } from '@ai-sdk/provider-utils';
import type { z } from 'zod/v4';
import type { FileAnnotation } from '../schemas/provider-metadata';
import type { ReasoningDetailUnion } from '../schemas/reasoning-details';
import type { MelaraUsageAccounting } from '../types/index';
import type {
  MelaraChatModelId,
  MelaraChatSettings,
} from '../types/melara-chat-settings';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import {
  InvalidResponseDataError,
  NoContentGeneratedError,
} from '@ai-sdk/provider';
import {
  combineHeaders,
  createEventSourceResponseHandler,
  createJsonResponseHandler,
  generateId,
  isParsableJson,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import messages from '../locales/en.json';
import {
  MelaraAPIError,
  melaraFailedResponseHandler,
} from '../schemas/error-response';
import { MelaraProviderMetadataSchema } from '../schemas/provider-metadata';
import { ReasoningDetailType } from '../schemas/reasoning-details';
import { computeTokenUsage, emptyUsage } from '../utils/compute-token-usage';
import {
  createFinishReason,
  mapMelaraFinishReason,
} from '../utils/map-finish-reason';
import { applyMergedProviderRouting } from '../utils/merge-provider-routing';
import { resolveReasoning } from '../utils/resolve-reasoning';
import { withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import { withStreamErrorHandling } from '../utils/with-stream-error-handling';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';
import { convertToMelaraChatMessages } from './convert-to-melara-chat-messages';
import {
  getBase64FromDataUrl,
  getImageMediaType,
  inferDocumentMediaType,
  isHttpImageUrl,
} from './file-url-utils';
import { getChatCompletionToolChoice } from './get-tool-choice';
import {
  MelaraNonStreamChatCompletionResponseSchema,
  MelaraStreamChatCompletionChunkSchema,
} from './schemas';

type MelaraChatConfig = {
  provider: string;
  compatibility: 'strict' | 'compatible';
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

export class MelaraChatLanguageModel implements LanguageModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly defaultObjectGenerationMode = 'tool' as const;

  readonly modelId: MelaraChatModelId;
  readonly supportsImageUrls = true;
  readonly supportedUrls: Record<string, RegExp[]> = {
    'image/*': [/^data:image\/[a-zA-Z0-9.+-]+;base64,/, /^https?:\/\/.+$/i],
    'video/*': [/^data:video\/[a-zA-Z0-9.+-]+;base64,/, /^https?:\/\/.+$/i],
    'application/*': [/^data:application\//, /^https?:\/\/.+$/],
  };
  readonly settings: MelaraChatSettings;

  private readonly config: MelaraChatConfig;

  constructor(
    modelId: MelaraChatModelId,
    settings: MelaraChatSettings,
    config: MelaraChatConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraChatLanguageModel,
  ): SerializedMelaraModel<MelaraChatSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraChatSettings>,
  ): MelaraChatLanguageModel {
    return new MelaraChatLanguageModel(data.modelId, data.settings, {
      ...defaultDeserializedConfig('melara.chat', data.config),
      compatibility: data.config?.compatibility ?? 'strict',
    });
  }

  private getArgs(
    {
      prompt,
      maxOutputTokens,
      temperature,
      topP,
      frequencyPenalty,
      presencePenalty,
      seed,
      stopSequences,
      responseFormat,
      topK,
      tools,
      toolChoice,
      reasoning,
      providerOptions,
    }: LanguageModelV4CallOptions,
    warnings: Array<SharedV4Warning>,
  ) {
    const baseArgs = {
      // model id:
      model: this.modelId,
      models: this.settings.models,

      // model specific settings:
      logit_bias: this.settings.logitBias,
      logprobs:
        this.settings.logprobs === true ||
        typeof this.settings.logprobs === 'number'
          ? true
          : undefined,
      top_logprobs:
        typeof this.settings.logprobs === 'number'
          ? this.settings.logprobs
          : typeof this.settings.logprobs === 'boolean'
            ? this.settings.logprobs
              ? 0
              : undefined
            : undefined,
      user: this.settings.user,
      parallel_tool_calls: this.settings.parallelToolCalls,

      // standardized settings (call-level options override model-level settings):
      max_tokens: maxOutputTokens ?? this.settings.maxTokens,
      temperature: temperature ?? this.settings.temperature,
      top_p: topP ?? this.settings.topP,
      frequency_penalty: frequencyPenalty ?? this.settings.frequencyPenalty,
      presence_penalty: presencePenalty ?? this.settings.presencePenalty,
      seed,

      stop: stopSequences,
      response_format:
        responseFormat?.type === 'json'
          ? responseFormat.schema != null
            ? {
                type: 'json_schema',
                json_schema: {
                  schema: responseFormat.schema,
                  strict: this.settings.structuredOutputs?.strict ?? true,
                  name: responseFormat.name ?? 'response',
                  ...(responseFormat.description && {
                    description: responseFormat.description,
                  }),
                },
              }
            : { type: 'json_object' }
          : undefined,
      top_k: topK ?? this.settings.topK,

      // messages:
      messages: convertToMelaraChatMessages(prompt),

      // Melara specific settings:
      include_reasoning: this.settings.includeReasoning,
      reasoning: resolveReasoning({
        reasoning,
        settingsReasoning: this.settings.reasoning,
        providerOptions,
      }),
      usage: this.settings.usage,

      // Web search settings:
      plugins: this.settings.plugins,
      web_search_options: this.settings.web_search_options,
      // Provider routing settings:
      provider: this.settings.provider,
      // Debug settings:
      debug: this.settings.debug,

      // Anthropic automatic caching:
      cache_control: this.settings.cache_control,

      // extra body:
      ...this.config.extraBody,
      ...this.settings.extraBody,
    };

    if (tools && tools.length > 0) {
      const mappedTools: Array<Record<string, unknown>> = [];

      for (const tool of tools) {
        if (tool.type === 'function') {
          const melaraOptions = tool.providerOptions?.melara as
            | Record<string, unknown>
            | undefined;
          const eagerInputStreaming = melaraOptions?.eager_input_streaming;
          const toolCacheControl =
            melaraOptions?.cache_control ?? melaraOptions?.cacheControl;

          if (tool.inputExamples?.length) {
            warnings.push({
              type: 'unsupported',
              feature: 'inputExamples',
              details: messages.warnings.inputExamples,
            });
          }

          mappedTools.push({
            type: 'function' as const,
            function: {
              name: tool.name,
              description: tool.description,
              parameters: tool.inputSchema,
              ...(tool.strict != null && { strict: tool.strict }),
            },
            ...(eagerInputStreaming != null && {
              eager_input_streaming: eagerInputStreaming,
            }),
            ...(toolCacheControl != null && {
              cache_control: toolCacheControl,
            }),
          });
        } else if (tool.type === 'provider') {
          mappedTools.push(mapProviderTool(tool));
        }
      }

      return {
        ...baseArgs,
        tools: mappedTools,
        tool_choice: toolChoice
          ? getChatCompletionToolChoice(toolChoice)
          : undefined,
      };
    }

    return baseArgs;
  }

  private addGuardrails<T extends object>(args: T, perCall: unknown) {
    return withGuardrails(
      args,
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      perCall,
    );
  }

  async doGenerate(options: LanguageModelV4CallOptions): Promise<{
    content: Array<LanguageModelV4Content>;
    finishReason: LanguageModelV4FinishReason;
    usage: LanguageModelV4Usage;
    warnings: Array<SharedV4Warning>;
    providerMetadata?: {
      melara: {
        provider: string;
        reasoning_details?: ReasoningDetailUnion[];
        usage: MelaraUsageAccounting;
      };
    };
    request?: { body?: unknown };
    response?: LanguageModelV4ResponseMetadata & {
      headers?: SharedV4Headers;
      body?: unknown;
    };
  }> {
    const providerOptions = options.providerOptions || {};
    const melaraOptions = providerOptions.melara || {};

    // Extract cacheControl (camelCase) and normalize to cache_control (snake_case)
    const { cacheControl, ...restMelaraOptions } = melaraOptions as Record<
      string,
      unknown
    >;

    const warnings: Array<SharedV4Warning> = [];
    const mergedArgs: Record<string, unknown> = {
      ...this.getArgs(options, warnings),
      ...restMelaraOptions,
      ...(cacheControl != null && !('cache_control' in restMelaraOptions)
        ? { cache_control: cacheControl }
        : {}),
    };
    applyMergedProviderRouting(
      mergedArgs,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      restMelaraOptions.provider,
    );
    if (mergedArgs.stream !== undefined) {
      mergedArgs.stream = false;
    }
    const args = this.addGuardrails(mergedArgs, restMelaraOptions.guardrails);

    const { value: responseValue, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({
          path: '/chat/completions',
          modelId: this.modelId,
        }),
        headers: combineHeaders(this.config.headers(), options.headers),
        body: args,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraNonStreamChatCompletionResponseSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    // Check if response is an error (HTTP 200 with error payload)
    if ('error' in responseValue) {
      const errorData = responseValue.error as {
        message: string;
        code?: string;
      };
      throw new MelaraAPIError({
        message: errorData.message,
        url: this.config.url({
          path: '/chat/completions',
          modelId: this.modelId,
        }),
        requestBodyValues: args,
        statusCode: 200,
        responseHeaders,
        data: { error: errorData },
      });
    }

    // Now TypeScript knows this is the success response
    const response = responseValue;

    const choice = response.choices[0];

    if (!choice) {
      throw new NoContentGeneratedError({
        message: messages.errors.noChoice,
      });
    }

    if (choice.error != null) {
      throw new MelaraAPIError({
        message: messages.errors.unknown,
        url: this.config.url({
          path: '/chat/completions',
          modelId: this.modelId,
        }),
        requestBodyValues: args,
        statusCode: 200,
        responseHeaders,
        data: { error: choice.error },
      });
    }

    const usageInfo: LanguageModelV4Usage = response.usage
      ? computeTokenUsage(response.usage)
      : emptyUsage();

    const reasoningDetails = choice.message.reasoning_details ?? [];

    const reasoning: Array<LanguageModelV4Content> =
      reasoningDetails.length > 0
        ? (reasoningDetails
            .map((detail) => {
              switch (detail.type) {
                case ReasoningDetailType.Text: {
                  if (detail.text) {
                    return {
                      type: 'reasoning' as const,
                      text: detail.text,
                      providerMetadata: {
                        melara: {
                          reasoning_details: [detail],
                        },
                      },
                    };
                  }
                  break;
                }
                case ReasoningDetailType.Summary: {
                  if (detail.summary) {
                    return {
                      type: 'reasoning' as const,
                      text: detail.summary,
                      providerMetadata: {
                        melara: {
                          reasoning_details: [detail],
                        },
                      },
                    };
                  }
                  break;
                }
                case ReasoningDetailType.Encrypted: {
                  // Encrypted reasoning is an opaque blob for multi-turn
                  // roundtripping. It is preserved in response-level
                  // providerMetadata.melara.reasoning_details and does
                  // not produce a visible reasoning content part.
                  break;
                }
                default: {
                  detail satisfies never;
                }
              }
              return null;
            })
            .filter((p) => p !== null) as Array<LanguageModelV4Content>)
        : choice.message.reasoning
          ? [
              {
                type: 'reasoning' as const,
                text: choice.message.reasoning,
              },
            ]
          : [];

    const content: Array<LanguageModelV4Content> = [];

    // Add reasoning content first
    content.push(...reasoning);

    if (choice.message.content) {
      content.push({
        type: 'text' as const,
        text: choice.message.content,
      });
    }

    if (choice.message.tool_calls) {
      // Only attach reasoning_details to the first tool call to avoid
      // duplicating thinking blocks for parallel tool calls (Claude)
      let reasoningDetailsAttachedToToolCall = false;

      // Track seen tool call IDs to ensure uniqueness. Some providers
      // return empty, null, or duplicate IDs for parallel tool calls.
      const seenToolCallIds = new Set<string>();

      for (const toolCall of choice.message.tool_calls) {
        let toolCallId = toolCall.id;

        if (!toolCallId || seenToolCallIds.has(toolCallId)) {
          toolCallId = generateId();
        }

        seenToolCallIds.add(toolCallId);

        content.push({
          type: 'tool-call' as const,
          toolCallId,
          toolName: toolCall.function.name,
          input: toolCall.function.arguments ?? '{}',
          providerMetadata: !reasoningDetailsAttachedToToolCall
            ? {
                melara: {
                  reasoning_details: reasoningDetails,
                },
              }
            : undefined,
        });
        reasoningDetailsAttachedToToolCall = true;
      }
    }

    if (choice.message.images) {
      for (const image of choice.message.images) {
        const imageUrl = image.image_url.url;
        content.push({
          type: 'file' as const,
          mediaType: getImageMediaType(imageUrl, 'image/jpeg'),
          data: isHttpImageUrl(imageUrl)
            ? {
                type: 'url' as const,
                url: new URL(imageUrl),
              }
            : {
                type: 'data' as const,
                data: getBase64FromDataUrl(imageUrl),
              },
        });
      }
    }

    if (choice.message.annotations) {
      for (const annotation of choice.message.annotations) {
        if (annotation.type === 'url_citation') {
          content.push({
            type: 'source' as const,
            sourceType: 'url' as const,
            id: generateId(),
            url: annotation.url_citation.url,
            title: annotation.url_citation.title ?? '',
            providerMetadata: {
              melara: {
                content: annotation.url_citation.content ?? '',
                startIndex: annotation.url_citation.start_index ?? 0,
                endIndex: annotation.url_citation.end_index ?? 0,
              },
            },
          });
        } else if (annotation.type === 'file') {
          content.push({
            type: 'source' as const,
            sourceType: 'document' as const,
            id: generateId(),
            mediaType: inferDocumentMediaType(annotation.file.name),
            title: annotation.file.name || annotation.file.hash,
            ...(annotation.file.name ? { filename: annotation.file.name } : {}),
            providerMetadata: {
              melara: {
                hash: annotation.file.hash,
              },
            },
          });
        } else if (annotation.type === 'file_annotation') {
          content.push({
            type: 'source' as const,
            sourceType: 'document' as const,
            id: generateId(),
            mediaType: 'application/octet-stream',
            title: annotation.file_annotation.file_id,
            providerMetadata: {
              melara: {
                fileId: annotation.file_annotation.file_id,
                ...(annotation.file_annotation.quote !== undefined
                  ? { quote: annotation.file_annotation.quote }
                  : {}),
              },
            },
          });
        }
      }
    }

    // Extract file annotations to expose in providerMetadata
    const fileAnnotations = choice.message.annotations?.filter(
      (
        a,
      ): a is {
        type: 'file';
        file: {
          hash: string;
          name: string;
          content?: Array<{ type: string; text?: string }>;
        };
      } => a.type === 'file',
    );

    // Fix for Gemini 3 thoughtSignature: when there are tool calls with encrypted
    // reasoning (thoughtSignature), the model returns 'stop' but expects continuation.
    // Override to 'tool-calls' so the SDK knows to continue the conversation.
    const hasToolCalls =
      choice.message.tool_calls && choice.message.tool_calls.length > 0;
    const hasEncryptedReasoning = reasoningDetails.some(
      (d) => d.type === ReasoningDetailType.Encrypted && d.data,
    );
    const shouldOverrideFinishReason =
      hasToolCalls && hasEncryptedReasoning && choice.finish_reason === 'stop';

    const mappedFinishReason = shouldOverrideFinishReason
      ? createFinishReason('tool-calls', choice.finish_reason ?? undefined)
      : mapMelaraFinishReason(choice.finish_reason);

    // Fix for #420: When finishReason is 'other' (unknown/missing) but tool calls
    // were made, infer 'tool-calls' so agentic loops continue correctly.
    const effectiveFinishReason =
      hasToolCalls && mappedFinishReason.unified === 'other'
        ? createFinishReason('tool-calls', mappedFinishReason.raw)
        : mappedFinishReason;

    return {
      content,
      finishReason: effectiveFinishReason,
      usage: usageInfo,
      warnings,
      providerMetadata: {
        melara: MelaraProviderMetadataSchema.parse({
          provider: response.provider ?? '',
          reasoning_details: choice.message.reasoning_details ?? [],
          annotations:
            fileAnnotations && fileAnnotations.length > 0
              ? fileAnnotations
              : undefined,
          usage: {
            promptTokens: usageInfo.inputTokens.total ?? 0,
            completionTokens: usageInfo.outputTokens.total ?? 0,
            totalTokens:
              (usageInfo.inputTokens.total ?? 0) +
              (usageInfo.outputTokens.total ?? 0),
            ...(response.usage?.cost != null
              ? { cost: response.usage.cost }
              : {}),
            ...(response.usage?.prompt_tokens_details?.cached_tokens != null
              ? {
                  promptTokensDetails: {
                    cachedTokens:
                      response.usage.prompt_tokens_details.cached_tokens,
                  },
                }
              : {}),
            ...(response.usage?.completion_tokens_details?.reasoning_tokens !=
            null
              ? {
                  completionTokensDetails: {
                    reasoningTokens:
                      response.usage.completion_tokens_details.reasoning_tokens,
                  },
                }
              : {}),
            ...(response.usage?.cost_details?.upstream_inference_cost != null
              ? {
                  costDetails: {
                    upstreamInferenceCost:
                      response.usage.cost_details.upstream_inference_cost,
                  },
                }
              : {}),
          },
        }),
      },
      request: { body: args },
      response: {
        id: response.id,
        modelId: response.model,
        headers: responseHeaders,
        body: response,
      },
    };
  }

  async doStream(options: LanguageModelV4CallOptions): Promise<{
    stream: ReadableStream<LanguageModelV4StreamPart>;
    warnings: Array<SharedV4Warning>;
    request?: { body?: unknown };
    response?: LanguageModelV4ResponseMetadata & {
      headers?: SharedV4Headers;
      body?: unknown;
    };
  }> {
    const providerOptions = options.providerOptions || {};
    const melaraOptions = providerOptions.melara || {};

    // Extract cacheControl (camelCase) and normalize to cache_control (snake_case)
    const { cacheControl, ...restMelaraOptions } = melaraOptions as Record<
      string,
      unknown
    >;

    const warnings: Array<SharedV4Warning> = [];
    const mergedArgs: Record<string, unknown> = {
      ...this.getArgs(options, warnings),
      ...restMelaraOptions,
      ...(cacheControl != null && !('cache_control' in restMelaraOptions)
        ? { cache_control: cacheControl }
        : {}),
    };
    applyMergedProviderRouting(
      mergedArgs,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      restMelaraOptions.provider,
    );
    if (mergedArgs.stream !== undefined) {
      mergedArgs.stream = false;
    }
    const args = this.addGuardrails(mergedArgs, restMelaraOptions.guardrails);

    const { value: response, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({
          path: '/chat/completions',
          modelId: this.modelId,
        }),
        headers: combineHeaders(this.config.headers(), options.headers),
        body: {
          ...args,
          stream: true,

          // only include stream_options when in strict compatibility mode:
          stream_options:
            this.config.compatibility === 'strict'
              ? {
                  include_usage: true,
                  // If user has requested usage accounting, make sure we get it in the stream
                  ...(this.settings.usage?.include
                    ? { include_usage: true }
                    : {}),
                }
              : undefined,
        },
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createEventSourceResponseHandler(
          MelaraStreamChatCompletionChunkSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    let streamError: unknown;
    const safeResponse = withStreamErrorHandling(response, (err) => {
      streamError = err;
    });

    const toolCalls: Array<{
      id: string;
      providerId?: string;
      type: 'function';
      function: {
        name: string;
        arguments: string;
      };
      inputStarted: boolean;
      sent: boolean;
    }> = [];
    const toolCallSlotByIndex = new Map<number, number>();

    // Track seen tool call IDs to ensure uniqueness. Some providers
    // return empty, null, or duplicate IDs for parallel tool calls.
    const seenToolCallIds = new Set<string>();

    let finishReason: LanguageModelV4FinishReason = createFinishReason('other');
    let receivedFinishReason = false;
    let receivedUsage = false;
    let hasStreamError = false;
    const usage: LanguageModelV4Usage = {
      inputTokens: {
        total: undefined,
        noCache: undefined,
        cacheRead: undefined,
        cacheWrite: undefined,
      },
      outputTokens: {
        total: undefined,
        text: undefined,
        reasoning: undefined,
      },
      raw: undefined,
    };

    // Track provider-specific usage information
    const melaraUsage: Partial<MelaraUsageAccounting> = {};

    // Track raw usage from the API response for usage.raw
    let rawUsage: JSONObject | undefined;

    // Track reasoning details to preserve for multi-turn conversations
    const accumulatedReasoningDetails: ReasoningDetailUnion[] = [];

    // Track whether reasoning_details have been attached to a tool call
    // For parallel tool calls (e.g., Claude with thinking), only the first tool call
    // should have reasoning_details to avoid duplicating thinking blocks
    let reasoningDetailsAttachedToToolCall = false;

    // Track file annotations to expose in providerMetadata
    const accumulatedFileAnnotations: FileAnnotation[] = [];

    let textStarted = false;
    let reasoningStarted = false;
    let textId: string | undefined;
    let reasoningId: string | undefined;
    let melaraResponseId: string | undefined;
    let provider: string | undefined;
    // The stream transformer has its own this, so capture the request URL here.
    const requestUrl = this.config.url({
      path: '/chat/completions',
      modelId: this.modelId,
    });

    return {
      stream: safeResponse.pipeThrough(
        new TransformStream<
          ParseResult<z.infer<typeof MelaraStreamChatCompletionChunkSchema>>,
          LanguageModelV4StreamPart
        >({
          start(controller) {
            controller.enqueue({ type: 'stream-start', warnings });
          },

          transform(chunk, controller) {
            // Emit raw chunk if requested (before anything else)
            if (options.includeRawChunks) {
              controller.enqueue({ type: 'raw', rawValue: chunk.rawValue });
            }

            if (!chunk.success) {
              hasStreamError = true;
              finishReason = createFinishReason('error');
              controller.enqueue({ type: 'error', error: chunk.error });
              return;
            }

            const value = chunk.value;

            if ('error' in value) {
              hasStreamError = true;
              finishReason = createFinishReason('error');
              controller.enqueue({
                type: 'error',
                error: new MelaraAPIError({
                  message: messages.errors.unknown,
                  url: requestUrl,
                  requestBodyValues: args,
                  statusCode: 200,
                  data: { error: value.error },
                }),
              });
              return;
            }

            if (value.provider) {
              provider = value.provider;
            }

            if (value.id) {
              melaraResponseId = value.id;
              controller.enqueue({
                type: 'response-metadata',
                id: value.id,
              });
            }

            if (value.model) {
              controller.enqueue({
                type: 'response-metadata',
                modelId: value.model,
              });
            }

            if (value.usage != null) {
              receivedUsage = true;
              const computed = computeTokenUsage(value.usage);
              Object.assign(usage.inputTokens, computed.inputTokens);
              Object.assign(usage.outputTokens, computed.outputTokens);

              rawUsage = value.usage as JSONObject;

              const promptTokens = value.usage.prompt_tokens ?? 0;
              const completionTokens = value.usage.completion_tokens ?? 0;
              melaraUsage.promptTokens = promptTokens;

              if (value.usage.prompt_tokens_details) {
                melaraUsage.promptTokensDetails = {
                  cachedTokens:
                    value.usage.prompt_tokens_details.cached_tokens ?? 0,
                };
              }

              melaraUsage.completionTokens = completionTokens;
              if (value.usage.completion_tokens_details) {
                melaraUsage.completionTokensDetails = {
                  reasoningTokens:
                    value.usage.completion_tokens_details.reasoning_tokens ?? 0,
                };
              }

              if (value.usage.cost != null) {
                melaraUsage.cost = value.usage.cost;
              }
              melaraUsage.totalTokens =
                value.usage.total_tokens ?? promptTokens + completionTokens;
              const upstreamInferenceCost =
                value.usage.cost_details?.upstream_inference_cost;
              if (upstreamInferenceCost != null) {
                melaraUsage.costDetails = {
                  upstreamInferenceCost,
                };
              }
            }

            const choice = value.choices?.[0];

            if (choice?.error != null) {
              hasStreamError = true;
              finishReason = createFinishReason('error');
              controller.enqueue({
                type: 'error',
                error: new MelaraAPIError({
                  message: messages.errors.unknown,
                  url: requestUrl,
                  requestBodyValues: args,
                  statusCode: 200,
                  data: { error: choice.error },
                }),
              });
              return;
            }

            if (choice?.finish_reason != null) {
              receivedFinishReason = true;
              if (!hasStreamError) {
                finishReason = mapMelaraFinishReason(choice.finish_reason);
              }
            }

            if (choice?.delta == null) {
              return;
            }

            const delta = choice.delta;

            const emitReasoningChunk = (chunkText: string) => {
              if (!reasoningStarted) {
                reasoningId = generateId();
                controller.enqueue({
                  type: 'reasoning-start',
                  id: reasoningId,
                });
                reasoningStarted = true;
              }
              controller.enqueue({
                type: 'reasoning-delta',
                delta: chunkText,
                id: reasoningId || generateId(),
              });
            };

            if (delta.reasoning_details && delta.reasoning_details.length > 0) {
              // Accumulate reasoning_details to preserve for multi-turn conversations.
              // Merge consecutive same-type text/summary deltas into a single
              // entry. Providers (e.g. OpenAI `openai-responses-v1`) stream a
              // logical reasoning block as many small deltas that all carry the
              // same `index` (frequently `index: 0`), so `index` cannot be used
              // to reassemble the array , reassembly is driven by the `type`
              // transition instead. Without merging summary deltas the array
              // fragments into one entry per delta, which breaks multi-turn
              // round-tripping when re-submitted (see issue #519, langchain #36400).
              for (const detail of delta.reasoning_details) {
                const lastDetail =
                  accumulatedReasoningDetails[
                    accumulatedReasoningDetails.length - 1
                  ];

                if (detail.type === ReasoningDetailType.Text) {
                  const sameId =
                    !lastDetail?.id ||
                    !detail.id ||
                    lastDetail.id === detail.id;
                  if (
                    lastDetail?.type === ReasoningDetailType.Text &&
                    sameId &&
                    !lastDetail.signature
                  ) {
                    lastDetail.text =
                      (lastDetail.text || '') + (detail.text || '');

                    if (!lastDetail.signature && detail.signature) {
                      lastDetail.signature = detail.signature;
                    }

                    if (!lastDetail.format && detail.format) {
                      lastDetail.format = detail.format;
                    }
                  } else {
                    accumulatedReasoningDetails.push({ ...detail });
                  }
                } else if (detail.type === ReasoningDetailType.Summary) {
                  const sameId =
                    !lastDetail?.id ||
                    !detail.id ||
                    lastDetail.id === detail.id;
                  if (
                    lastDetail?.type === ReasoningDetailType.Summary &&
                    sameId
                  ) {
                    lastDetail.summary =
                      (lastDetail.summary || '') + (detail.summary || '');

                    if (!lastDetail.format && detail.format) {
                      lastDetail.format = detail.format;
                    }
                  } else {
                    accumulatedReasoningDetails.push({ ...detail });
                  }
                } else {
                  // Encrypted details are opaque blobs (each has its own id);
                  // they are discrete and must be pushed as-is, never merged.
                  accumulatedReasoningDetails.push(detail);
                }
              }

              // Only emit reasoning events if text content has not started yet.
              // Late-arriving reasoning_details (e.g. a signature-only delta
              // after text has begun) are still accumulated above for multi-turn
              // roundtrip via the finish event's providerMetadata, but must not
              // start a new reasoning block , doing so would create duplicate
              // reasoning parts in the UIMessage.
              if (!textStarted) {
                for (const detail of delta.reasoning_details) {
                  switch (detail.type) {
                    case ReasoningDetailType.Text: {
                      // Emit even when detail.text is empty/undefined , a signature-only
                      // delta (no text, just signature) must still be emitted so that
                      // the signature propagates to the reasoning part's providerMetadata.
                      emitReasoningChunk(detail.text || '');
                      break;
                    }
                    case ReasoningDetailType.Encrypted: {
                      // Encrypted reasoning is an opaque blob for multi-turn
                      // roundtripping. It is accumulated in
                      // accumulatedReasoningDetails but does not produce a
                      // visible reasoning delta.
                      break;
                    }
                    case ReasoningDetailType.Summary: {
                      if (detail.summary) {
                        emitReasoningChunk(detail.summary);
                      }
                      break;
                    }
                    default: {
                      detail satisfies never;
                      break;
                    }
                  }
                }
              }
            } else if (delta.reasoning && !textStarted) {
              emitReasoningChunk(delta.reasoning);
            }

            if (delta.content) {
              // If reasoning was previously active and now we're starting text content,
              // we should end the reasoning first to maintain proper order
              if (reasoningStarted && !textStarted) {
                controller.enqueue({
                  type: 'reasoning-end',
                  id: reasoningId || generateId(),
                  // Always include accumulated reasoning_details so the AI SDK can
                  // update the reasoning part's providerMetadata with the correct
                  // signature.  The signature typically arrives in the last delta,
                  // but reasoning-start only carries the first delta's metadata.
                  // An empty array is intentional , it signals the provider produced
                  // no reasoning tokens this turn (e.g. DeepSeek V4).
                  providerMetadata: {
                    melara: {
                      reasoning_details: accumulatedReasoningDetails,
                    },
                  },
                });
                reasoningStarted = false; // Mark as ended so we don't end it again in flush
              }

              if (!textStarted) {
                textId = melaraResponseId || generateId();
                controller.enqueue({
                  type: 'text-start',
                  id: textId,
                });
                textStarted = true;
              }
              controller.enqueue({
                type: 'text-delta',
                delta: delta.content,
                id: textId || generateId(),
              });
            }

            if (delta.annotations) {
              for (const annotation of delta.annotations) {
                if (annotation.type === 'url_citation') {
                  controller.enqueue({
                    type: 'source',
                    sourceType: 'url' as const,
                    id: generateId(),
                    url: annotation.url_citation.url,
                    title: annotation.url_citation.title ?? '',
                    providerMetadata: {
                      melara: {
                        content: annotation.url_citation.content ?? '',
                        startIndex: annotation.url_citation.start_index ?? 0,
                        endIndex: annotation.url_citation.end_index ?? 0,
                      },
                    },
                  });
                } else if (annotation.type === 'file') {
                  const file = (annotation as { file?: unknown }).file;
                  if (
                    file &&
                    typeof file === 'object' &&
                    'hash' in file &&
                    'name' in file
                  ) {
                    accumulatedFileAnnotations.push(
                      annotation as FileAnnotation,
                    );
                    const fileRecord = file as { hash: string; name: string };
                    controller.enqueue({
                      type: 'source',
                      sourceType: 'document' as const,
                      id: generateId(),
                      mediaType: inferDocumentMediaType(fileRecord.name),
                      title: fileRecord.name || fileRecord.hash,
                      ...(fileRecord.name ? { filename: fileRecord.name } : {}),
                      providerMetadata: {
                        melara: {
                          hash: fileRecord.hash,
                        },
                      },
                    });
                  }
                } else if (annotation.type === 'file_annotation') {
                  controller.enqueue({
                    type: 'source',
                    sourceType: 'document' as const,
                    id: generateId(),
                    mediaType: 'application/octet-stream',
                    title: annotation.file_annotation.file_id,
                    providerMetadata: {
                      melara: {
                        fileId: annotation.file_annotation.file_id,
                        ...(annotation.file_annotation.quote !== undefined
                          ? { quote: annotation.file_annotation.quote }
                          : {}),
                      },
                    },
                  });
                }
              }
            }

            if (delta.tool_calls != null) {
              if (textStarted) {
                controller.enqueue({
                  type: 'text-end',
                  id: textId || generateId(),
                });
                textStarted = false;
              }

              for (const toolCallDelta of delta.tool_calls) {
                const rawIndex = toolCallDelta.index;
                let slot: number;
                if (rawIndex != null) {
                  const existingSlot = toolCallSlotByIndex.get(rawIndex);
                  const existing =
                    existingSlot != null ? toolCalls[existingSlot] : undefined;
                  const startsNewCallAtIndex =
                    existing != null &&
                    toolCallDelta.id != null &&
                    toolCallDelta.id !== '' &&
                    existing.providerId != null &&
                    toolCallDelta.id !== existing.providerId;
                  if (existingSlot == null || startsNewCallAtIndex) {
                    slot = toolCalls.length;
                    toolCallSlotByIndex.set(rawIndex, slot);
                  } else {
                    slot = existingSlot;
                  }
                } else if (
                  toolCallDelta.id != null &&
                  toolCallDelta.id !== '' &&
                  toolCallDelta.function?.name != null &&
                  (toolCalls.length === 0 ||
                    toolCalls[toolCalls.length - 1]?.providerId !==
                      toolCallDelta.id)
                ) {
                  slot = toolCalls.length;
                } else {
                  slot = toolCalls.length > 0 ? toolCalls.length - 1 : 0;
                }

                if (toolCalls[slot] == null) {
                  if (
                    toolCallDelta.type !== undefined &&
                    toolCallDelta.type !== 'function'
                  ) {
                    throw new InvalidResponseDataError({
                      data: toolCallDelta,
                      message: messages.errors.expectedFunction,
                    });
                  }

                  if (toolCallDelta.function?.name == null) {
                    throw new InvalidResponseDataError({
                      data: toolCallDelta,
                      message: messages.errors.expectedFunctionName,
                    });
                  }

                  const providerId = toolCallDelta.id || undefined;
                  let toolCallId = providerId ?? '';
                  if (!toolCallId || seenToolCallIds.has(toolCallId)) {
                    toolCallId = generateId();
                  }
                  seenToolCallIds.add(toolCallId);

                  const initialArguments =
                    toolCallDelta.function.arguments ?? '';
                  toolCalls[slot] = {
                    id: toolCallId,
                    ...(providerId !== undefined ? { providerId } : {}),
                    type: 'function',
                    function: {
                      name: toolCallDelta.function.name,
                      arguments: initialArguments,
                    },
                    inputStarted: true,
                    sent: false,
                  };

                  controller.enqueue({
                    type: 'tool-input-start',
                    id: toolCallId,
                    toolName: toolCallDelta.function.name,
                  });

                  if (initialArguments) {
                    controller.enqueue({
                      type: 'tool-input-delta',
                      id: toolCallId,
                      delta: initialArguments,
                    });
                  }

                  continue;
                }

                const toolCall = toolCalls[slot];

                if (toolCall == null) {
                  throw new InvalidResponseDataError({
                    data: {
                      index: slot,
                      toolCallsLength: toolCalls.length,
                      toolCallDelta,
                    },
                    message: messages.errors.missingToolMerge.replace(
                      '{index}',
                      String(slot),
                    ),
                  });
                }

                if (!toolCall.providerId && toolCallDelta.id) {
                  toolCall.providerId = toolCallDelta.id;
                }

                if (!toolCall.inputStarted) {
                  toolCall.inputStarted = true;
                  controller.enqueue({
                    type: 'tool-input-start',
                    id: toolCall.id,
                    toolName: toolCall.function.name,
                  });

                  if (toolCall.function.arguments) {
                    controller.enqueue({
                      type: 'tool-input-delta',
                      id: toolCall.id,
                      delta: toolCall.function.arguments,
                    });
                  }
                }

                const deltaArguments = toolCallDelta.function?.arguments;
                if (deltaArguments != null && deltaArguments !== '') {
                  toolCall.function.arguments += deltaArguments;
                  controller.enqueue({
                    type: 'tool-input-delta',
                    id: toolCall.id,
                    delta: deltaArguments,
                  });
                }
              }
            }

            if (delta.images != null) {
              for (const image of delta.images) {
                const imageUrl = image.image_url.url;
                controller.enqueue({
                  type: 'file',
                  mediaType: getImageMediaType(imageUrl, 'image/jpeg'),
                  data: isHttpImageUrl(imageUrl)
                    ? {
                        type: 'url',
                        url: new URL(imageUrl),
                      }
                    : {
                        type: 'data',
                        data: getBase64FromDataUrl(imageUrl),
                      },
                });
              }
            }
          },

          flush(controller) {
            const hasToolCalls = toolCalls.length > 0;

            if (streamError != null) {
              finishReason = createFinishReason('error');
              controller.enqueue({ type: 'error', error: streamError });
            }

            // Fix for Gemini 3 thoughtSignature: when there are tool calls with encrypted
            // reasoning (thoughtSignature), the model returns 'stop' but expects continuation.
            // Override to 'tool-calls' so the SDK knows to continue the conversation.
            const hasEncryptedReasoning = accumulatedReasoningDetails.some(
              (d) => d.type === ReasoningDetailType.Encrypted && d.data,
            );
            if (
              hasToolCalls &&
              hasEncryptedReasoning &&
              finishReason.unified === 'stop'
            ) {
              finishReason = createFinishReason('tool-calls', finishReason.raw);
            }

            const cutToolCall =
              !receivedFinishReason &&
              toolCalls.some(
                (toolCall) =>
                  toolCall &&
                  !toolCall.sent &&
                  (toolCall.function.arguments.trim() === '' ||
                    (!receivedUsage &&
                      !isParsableJson(toolCall.function.arguments))),
              );
            if (cutToolCall && finishReason.unified !== 'error') {
              finishReason = createFinishReason('error');
              controller.enqueue({
                type: 'error',
                error: new InvalidResponseDataError({
                  data: undefined,
                  message: messages.errors.toolCallIncomplete,
                }),
              });
            }

            // Fix for #420: When finishReason is 'other' (unknown/missing) but tool calls
            // were made, infer 'tool-calls' so agentic loops continue correctly.
            if (hasToolCalls && finishReason.unified === 'other') {
              finishReason = createFinishReason('tool-calls', finishReason.raw);
            }

            if (
              finishReason.unified === 'tool-calls' ||
              finishReason.unified === 'stop'
            ) {
              for (const toolCall of toolCalls) {
                if (
                  !toolCall ||
                  toolCall.sent ||
                  (finishReason.unified === 'stop' &&
                    toolCall.function.arguments.trim() !== '' &&
                    !isParsableJson(toolCall.function.arguments))
                ) {
                  continue;
                }
                const input = toolCall.function.arguments.trim() || '{}';

                if (!toolCall.inputStarted) {
                  controller.enqueue({
                    type: 'tool-input-start',
                    id: toolCall.id,
                    toolName: toolCall.function.name,
                  });
                  controller.enqueue({
                    type: 'tool-input-delta',
                    id: toolCall.id,
                    delta: input,
                  });
                }

                controller.enqueue({
                  type: 'tool-input-end',
                  id: toolCall.id,
                });

                controller.enqueue({
                  type: 'tool-call',
                  toolCallId: toolCall.id,
                  toolName: toolCall.function.name,
                  input,
                  providerMetadata: !reasoningDetailsAttachedToToolCall
                    ? {
                        melara: {
                          reasoning_details: accumulatedReasoningDetails,
                        },
                      }
                    : undefined,
                });
                reasoningDetailsAttachedToToolCall = true;
                toolCall.sent = true;
              }
            }

            for (const toolCall of toolCalls) {
              if (toolCall?.inputStarted && !toolCall.sent) {
                controller.enqueue({
                  type: 'tool-input-end',
                  id: toolCall.id,
                });
                toolCall.inputStarted = false;
              }
            }

            // End reasoning first if it was started, to maintain proper order
            if (reasoningStarted) {
              controller.enqueue({
                type: 'reasoning-end',
                id: reasoningId || generateId(),
                // Always include accumulated reasoning_details so the AI SDK can
                // update the reasoning part's providerMetadata.  An empty array is
                // intentional , it signals the provider produced no reasoning tokens.
                providerMetadata: {
                  melara: {
                    reasoning_details: accumulatedReasoningDetails,
                  },
                },
              });
            }
            if (textStarted) {
              controller.enqueue({
                type: 'text-end',
                id: textId || generateId(),
              });
            }

            const melaraMetadata: {
              usage: Partial<MelaraUsageAccounting>;
              provider?: string;
              reasoning_details?: ReasoningDetailUnion[];
              annotations?: FileAnnotation[];
            } = {
              usage: melaraUsage,
            };

            // Only include provider if it's actually set
            if (provider !== undefined) {
              melaraMetadata.provider = provider;
            }

            // Always include reasoning_details in finish metadata, even when empty.
            // Some providers (e.g. DeepSeek V4) return reasoning_details: [] on turns
            // where they produced no visible reasoning tokens, and they require the
            // field to be sent back in subsequent turns to maintain conversation state.
            melaraMetadata.reasoning_details = accumulatedReasoningDetails;

            // Include accumulated file annotations if any were received
            if (accumulatedFileAnnotations.length > 0) {
              melaraMetadata.annotations = accumulatedFileAnnotations;
            }

            // Fix for #419: When standard usage totals are still undefined but
            // melaraUsage has valid token data, copy values as a fallback.
            // Some providers may deliver usage in a format where the standard
            // usage fields don't get populated through computeTokenUsage().
            if (
              usage.inputTokens.total === undefined &&
              melaraUsage.promptTokens !== undefined
            ) {
              usage.inputTokens.total = melaraUsage.promptTokens;
            }
            if (
              usage.outputTokens.total === undefined &&
              melaraUsage.completionTokens !== undefined
            ) {
              usage.outputTokens.total = melaraUsage.completionTokens;
            }

            // Set raw usage before emitting finish event
            usage.raw = rawUsage;

            controller.enqueue({
              type: 'finish',
              finishReason,
              usage,
              providerMetadata: {
                melara: melaraMetadata,
              },
            });
          },
        }),
      ),
      warnings,
      request: { body: args },
      response: { headers: responseHeaders },
    };
  }
}

/**
 * Maps a provider-defined tool to the Melara API server tool format.
 *
 * Provider tool IDs follow the format `melara.<tool_name>`, which maps
 * to `melara:<tool_name>` in the API request tools array.
 */
function mapProviderTool(
  tool: LanguageModelV4ProviderTool,
): Record<string, unknown> {
  const dotIndex = tool.id.indexOf('.');
  if (dotIndex <= 0 || dotIndex === tool.id.length - 1) {
    throw new Error(
      messages.errors.invalidProviderToolId.replace('{id}', tool.id),
    );
  }
  const provider = tool.id.slice(0, dotIndex);
  const toolName = tool.id.slice(dotIndex + 1);
  const apiToolType = `${provider}:${toolName}`;

  const mappedArgs: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(tool.args ?? {})) {
    if (value !== undefined) {
      mappedArgs[camelToSnake(key)] = camelToSnakeValue(value);
    }
  }

  const keys = Object.keys(mappedArgs);
  if (keys.length === 0) {
    return { type: apiToolType };
  }
  const nested =
    keys.length === 1 &&
    keys[0] === 'parameters' &&
    mappedArgs.parameters !== null &&
    typeof mappedArgs.parameters === 'object' &&
    !Array.isArray(mappedArgs.parameters)
      ? (mappedArgs.parameters as Record<string, unknown>)
      : mappedArgs;

  return {
    type: apiToolType,
    parameters: nested,
  };
}

function camelToSnakeValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(camelToSnakeValue);
  }
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value)) {
      if (entry !== undefined) {
        out[camelToSnake(key)] = camelToSnakeValue(entry);
      }
    }
    return out;
  }
  return value;
}

function camelToSnake(str: string): string {
  return str.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);
}
