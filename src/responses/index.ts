import type {
  JSONObject,
  LanguageModelV4,
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4FinishReason,
  LanguageModelV4ProviderTool,
  LanguageModelV4ResponseMetadata,
  LanguageModelV4Source,
  LanguageModelV4StreamPart,
  LanguageModelV4Usage,
  SharedV4Headers,
  SharedV4Warning,
} from '@ai-sdk/provider';
import type { ParseResult } from '@ai-sdk/provider-utils';
import type { z } from 'zod/v4';
import type {
  MelaraResponsesModelId,
  MelaraResponsesSettings,
} from '../types/melara-responses-settings';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';
import type {
  MelaraResponsesAnnotation,
  MelaraResponsesOutputItem,
  MelaraResponsesStreamPayload,
  MelaraResponsesSuccess,
  MelaraResponsesUsage,
} from './schemas';

import {
  combineHeaders,
  createEventSourceResponseHandler,
  createJsonResponseHandler,
  generateId,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import { inferDocumentMediaType } from '../chat/file-url-utils';
import messages from '../locales/en.json';
import {
  MelaraAPIError,
  melaraFailedResponseHandler,
} from '../schemas/error-response';
import { computeTokenUsage, emptyUsage } from '../utils/compute-token-usage';
import { createFinishReason } from '../utils/map-finish-reason';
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
import { convertToMelaraResponsesInput } from './convert-to-melara-responses-input';
import {
  MelaraResponsesResultSchema,
  MelaraResponsesStreamEventSchema,
} from './schemas';

type MelaraResponsesConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

export class MelaraResponsesLanguageModel implements LanguageModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraResponsesModelId;
  readonly settings: MelaraResponsesSettings;

  readonly supportedUrls: Record<string, RegExp[]> = {
    'image/*': [/^data:image\/[a-zA-Z0-9.+-]+;base64,/, /^https?:\/\/.+$/i],
    'application/*': [/^data:application\//, /^https?:\/\/.+$/],
  };

  private readonly config: MelaraResponsesConfig;

  constructor(
    modelId: MelaraResponsesModelId,
    settings: MelaraResponsesSettings,
    config: MelaraResponsesConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraResponsesLanguageModel,
  ): SerializedMelaraModel<MelaraResponsesSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraResponsesSettings>,
  ): MelaraResponsesLanguageModel {
    return new MelaraResponsesLanguageModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.responses', data.config),
    );
  }

  private getArgs(
    options: LanguageModelV4CallOptions,
    warnings: Array<SharedV4Warning>,
  ): Record<string, unknown> {
    const {
      prompt,
      maxOutputTokens,
      temperature,
      topP,
      topK,
      frequencyPenalty,
      presencePenalty,
      responseFormat,
      tools,
      toolChoice,
      reasoning,
      providerOptions,
    } = options;

    const textConfig =
      responseFormat?.type === 'json'
        ? {
            format:
              responseFormat.schema != null
                ? {
                    type: 'json_schema',
                    name: responseFormat.name ?? 'response',
                    schema: responseFormat.schema,
                    strict: this.settings.structuredOutputs?.strict ?? true,
                    ...(responseFormat.description && {
                      description: responseFormat.description,
                    }),
                  }
                : { type: 'json_object' },
          }
        : undefined;

    const baseArgs: Record<string, unknown> = {
      model: this.modelId,
      models: this.settings.models,
      input: convertToMelaraResponsesInput(prompt),
      store: this.settings.store ?? false,
      instructions: this.settings.instructions,
      parallel_tool_calls: this.settings.parallelToolCalls,
      truncation: this.settings.truncation,
      service_tier: this.settings.serviceTier,
      user: this.settings.user,
      max_output_tokens: maxOutputTokens ?? this.settings.maxTokens,
      temperature: temperature ?? this.settings.temperature,
      top_p: topP ?? this.settings.topP,
      top_k: topK ?? this.settings.topK,
      frequency_penalty: frequencyPenalty ?? this.settings.frequencyPenalty,
      presence_penalty: presencePenalty ?? this.settings.presencePenalty,
      text: textConfig,
      reasoning: resolveReasoning({
        reasoning,
        settingsReasoning: this.settings.reasoning,
        providerOptions,
      }),
      plugins: this.settings.plugins,
      web_search_options: this.settings.web_search_options,
      provider: this.settings.provider,
      cache_control: this.settings.cache_control,
      ...this.config.extraBody,
      ...this.settings.extraBody,
    };

    if (tools && tools.length > 0) {
      const mappedTools: Array<Record<string, unknown>> = [];
      for (const tool of tools) {
        if (tool.type === 'function') {
          if (tool.inputExamples?.length) {
            warnings.push({
              type: 'unsupported',
              feature: 'inputExamples',
              details: messages.warnings.inputExamples,
            });
          }
          mappedTools.push({
            type: 'function',
            name: tool.name,
            description: tool.description,
            parameters: tool.inputSchema,
            ...(tool.strict != null ? { strict: tool.strict } : {}),
          });
        } else if (tool.type === 'provider') {
          mappedTools.push(mapResponsesProviderTool(tool));
        }
      }
      baseArgs.tools = mappedTools;
      if (toolChoice) {
        baseArgs.tool_choice = mapResponsesToolChoice(toolChoice);
      }
    }

    const melaraOptions = (providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const { cacheControl, ...restMelaraOptions } = melaraOptions;
    const merged: Record<string, unknown> = {
      ...baseArgs,
      ...restMelaraOptions,
      ...(cacheControl != null && !('cache_control' in restMelaraOptions)
        ? { cache_control: cacheControl }
        : {}),
    };
    applyMergedProviderRouting(
      merged,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      restMelaraOptions.provider,
    );

    return withGuardrails(
      merged,
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      restMelaraOptions.guardrails,
    );
  }

  async doGenerate(options: LanguageModelV4CallOptions): Promise<{
    content: Array<LanguageModelV4Content>;
    finishReason: LanguageModelV4FinishReason;
    usage: LanguageModelV4Usage;
    warnings: Array<SharedV4Warning>;
    providerMetadata?: { melara: JSONObject };
    request?: { body?: unknown };
    response?: LanguageModelV4ResponseMetadata & {
      headers?: SharedV4Headers;
      body?: unknown;
    };
  }> {
    const warnings: Array<SharedV4Warning> = [];
    const args = this.getArgs(options, warnings);
    args.stream = false;

    const url = this.config.url({ path: '/responses', modelId: this.modelId });
    const { value: responseValue, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url,
        headers: combineHeaders(this.config.headers(), options.headers),
        body: args,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraResponsesResultSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    if ('error' in responseValue && !('output' in responseValue)) {
      throw new MelaraAPIError({
        message: responseValue.error.message,
        url,
        requestBodyValues: args,
        statusCode: 200,
        responseHeaders,
        data: { error: responseValue.error },
      });
    }

    const response = responseValue as MelaraResponsesSuccess;
    if (response.status === 'failed' && response.error) {
      throw new MelaraAPIError({
        message: response.error.message ?? messages.errors.unknown,
        url,
        requestBodyValues: args,
        statusCode: 200,
        responseHeaders,
        data: { error: response.error },
      });
    }

    const content: Array<LanguageModelV4Content> = [];
    let hasToolCall = false;

    for (const item of response.output) {
      appendOutputItemContent(item, content, () => {
        hasToolCall = true;
      });
    }

    const usage = response.usage
      ? mapResponsesUsage(response.usage)
      : emptyUsage();
    const finishReason = mapResponsesFinishReason(response, hasToolCall);

    return {
      content,
      finishReason,
      usage,
      warnings,
      providerMetadata: {
        melara: buildResponsesMetadata(response, usage),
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
    const warnings: Array<SharedV4Warning> = [];
    const args = this.getArgs(options, warnings);
    args.stream = true;

    const url = this.config.url({ path: '/responses', modelId: this.modelId });
    const { value: response, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url,
        headers: combineHeaders(this.config.headers(), options.headers),
        body: args,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createEventSourceResponseHandler(
          MelaraResponsesStreamEventSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    let streamError: unknown;
    const safeResponse = withStreamErrorHandling(response, (err) => {
      streamError = err;
    });

    const openTextIds = new Set<string>();
    const openReasoningIds = new Set<string>();
    const toolCallsByItemId = new Map<
      string,
      {
        callId: string;
        name: string;
        arguments: string;
        inputStarted: boolean;
        sent: boolean;
      }
    >();

    let finishReason: LanguageModelV4FinishReason = createFinishReason('stop');
    let hasStreamError = false;
    let hasToolCall = false;
    let usage: LanguageModelV4Usage = emptyUsage();
    let finalResponse: MelaraResponsesSuccess | undefined;

    return {
      stream: safeResponse.pipeThrough(
        new TransformStream<
          ParseResult<z.infer<typeof MelaraResponsesStreamEventSchema>>,
          LanguageModelV4StreamPart
        >({
          start(controller) {
            controller.enqueue({ type: 'stream-start', warnings });
          },

          transform(chunk, controller) {
            if (options.includeRawChunks) {
              controller.enqueue({ type: 'raw', rawValue: chunk.rawValue });
            }

            if (!chunk.success) {
              hasStreamError = true;
              finishReason = createFinishReason('error');
              controller.enqueue({ type: 'error', error: chunk.error });
              return;
            }

            const rawEvent = chunk.value;
            if ('error' in rawEvent && !('type' in rawEvent)) {
              hasStreamError = true;
              finishReason = createFinishReason('error');
              controller.enqueue({
                type: 'error',
                error: new MelaraAPIError({
                  message: rawEvent.error.message,
                  url,
                  requestBodyValues: args,
                  statusCode: 200,
                  data: { error: rawEvent.error },
                }),
              });
              return;
            }

            const event = rawEvent as MelaraResponsesStreamPayload;
            if (typeof event.type !== 'string') {
              return;
            }

            switch (event.type) {
              case 'response.created':
              case 'response.in_progress': {
                if (event.response?.id || event.response?.model) {
                  controller.enqueue({
                    type: 'response-metadata',
                    ...(event.response.id ? { id: event.response.id } : {}),
                    ...(event.response.model
                      ? { modelId: event.response.model }
                      : {}),
                  });
                }
                break;
              }

              case 'response.output_item.added': {
                const item = event.item;
                if (!item) {
                  break;
                }
                const itemId = item.id ?? generateId();
                if (item.type === 'function_call') {
                  hasToolCall = true;
                  const callId = item.call_id ?? itemId;
                  const name = item.name ?? '';
                  toolCallsByItemId.set(itemId, {
                    callId,
                    name,
                    arguments: item.arguments ?? '',
                    inputStarted: true,
                    sent: false,
                  });
                  controller.enqueue({
                    type: 'tool-input-start',
                    id: callId,
                    toolName: name,
                  });
                  if (item.arguments) {
                    controller.enqueue({
                      type: 'tool-input-delta',
                      id: callId,
                      delta: item.arguments,
                    });
                  }
                } else if (item.type === 'reasoning') {
                  if (!openReasoningIds.has(itemId)) {
                    openReasoningIds.add(itemId);
                    controller.enqueue({
                      type: 'reasoning-start',
                      id: itemId,
                    });
                  }
                }
                break;
              }

              case 'response.reasoning_summary_text.delta':
              case 'response.reasoning_text.delta': {
                const delta = event.delta ?? '';
                if (!delta) {
                  break;
                }
                const itemId = event.item_id ?? 'reasoning-0';
                if (!openReasoningIds.has(itemId)) {
                  openReasoningIds.add(itemId);
                  controller.enqueue({ type: 'reasoning-start', id: itemId });
                }
                controller.enqueue({
                  type: 'reasoning-delta',
                  id: itemId,
                  delta,
                });
                break;
              }

              case 'response.output_text.delta': {
                const delta = event.delta ?? '';
                const itemId = event.item_id ?? 'text-0';
                if (!openTextIds.has(itemId)) {
                  openTextIds.add(itemId);
                  controller.enqueue({ type: 'text-start', id: itemId });
                }
                controller.enqueue({
                  type: 'text-delta',
                  id: itemId,
                  delta,
                });
                break;
              }

              case 'response.output_text.done': {
                const itemId = event.item_id ?? 'text-0';
                if (openTextIds.has(itemId)) {
                  controller.enqueue({ type: 'text-end', id: itemId });
                  openTextIds.delete(itemId);
                }
                break;
              }

              case 'response.output_text.annotation.added': {
                if (event.annotation) {
                  const source = mapResponsesAnnotation(event.annotation);
                  if (source) {
                    controller.enqueue(source);
                  }
                }
                break;
              }

              case 'response.function_call_arguments.delta': {
                const itemId = event.item_id;
                const entry = itemId
                  ? toolCallsByItemId.get(itemId)
                  : undefined;
                const delta = event.delta ?? '';
                if (entry && !entry.sent && delta.length > 0) {
                  entry.arguments += delta;
                  controller.enqueue({
                    type: 'tool-input-delta',
                    id: entry.callId,
                    delta,
                  });
                }
                break;
              }

              case 'response.function_call_arguments.done': {
                const itemId = event.item_id;
                const entry = itemId
                  ? toolCallsByItemId.get(itemId)
                  : undefined;
                if (entry && !entry.sent) {
                  const finalArgs = event.arguments ?? entry.arguments;
                  entry.arguments = finalArgs || '{}';
                  controller.enqueue({
                    type: 'tool-input-end',
                    id: entry.callId,
                  });
                  controller.enqueue({
                    type: 'tool-call',
                    toolCallId: entry.callId,
                    toolName: entry.name,
                    input: entry.arguments,
                  });
                  entry.sent = true;
                }
                break;
              }

              case 'response.output_item.done': {
                const item = event.item;
                if (!item) {
                  break;
                }
                const itemId = item.id ?? event.item_id;
                if (item.type === 'reasoning' && itemId) {
                  if (openReasoningIds.has(itemId)) {
                    controller.enqueue({
                      type: 'reasoning-end',
                      id: itemId,
                      ...(item.encrypted_content
                        ? {
                            providerMetadata: {
                              melara: {
                                itemId,
                                encrypted_content: item.encrypted_content,
                              },
                            },
                          }
                        : {}),
                    });
                    openReasoningIds.delete(itemId);
                  }
                } else if (item.type === 'message' && itemId) {
                  if (openTextIds.has(itemId)) {
                    controller.enqueue({ type: 'text-end', id: itemId });
                    openTextIds.delete(itemId);
                  }
                } else if (item.type === 'function_call') {
                  hasToolCall = true;
                  const entry = itemId
                    ? toolCallsByItemId.get(itemId)
                    : undefined;
                  if (entry && !entry.sent) {
                    const finalArgs = item.arguments ?? entry.arguments ?? '{}';
                    controller.enqueue({
                      type: 'tool-input-end',
                      id: entry.callId,
                    });
                    controller.enqueue({
                      type: 'tool-call',
                      toolCallId: entry.callId,
                      toolName: entry.name || item.name || '',
                      input: finalArgs || '{}',
                    });
                    entry.sent = true;
                  } else if (!entry) {
                    const callId = item.call_id ?? itemId ?? generateId();
                    const name = item.name ?? '';
                    const input = item.arguments ?? '{}';
                    controller.enqueue({
                      type: 'tool-input-start',
                      id: callId,
                      toolName: name,
                    });
                    controller.enqueue({
                      type: 'tool-input-delta',
                      id: callId,
                      delta: input,
                    });
                    controller.enqueue({
                      type: 'tool-input-end',
                      id: callId,
                    });
                    controller.enqueue({
                      type: 'tool-call',
                      toolCallId: callId,
                      toolName: name,
                      input,
                    });
                  }
                } else if (item.type === 'mcp_approval_request') {
                  const approvalId = item.id ?? generateId();
                  controller.enqueue({
                    type: 'tool-call',
                    toolCallId: approvalId,
                    toolName: item.name ?? 'mcp_tool',
                    input: item.arguments ?? '{}',
                    providerExecuted: true,
                  });
                  controller.enqueue({
                    type: 'tool-approval-request',
                    approvalId,
                    toolCallId: approvalId,
                  });
                } else if (
                  item.type === 'image_generation_call' &&
                  item.result
                ) {
                  controller.enqueue({
                    type: 'file',
                    mediaType: `image/${item.output_format ?? 'png'}`,
                    data: { type: 'data', data: item.result },
                  });
                }
                break;
              }

              case 'response.completed':
              case 'response.incomplete': {
                if (event.response) {
                  finalResponse = event.response;
                  if (event.response.usage) {
                    usage = mapResponsesUsage(event.response.usage);
                  }
                  if (!hasStreamError) {
                    finishReason = mapResponsesFinishReason(
                      event.response,
                      hasToolCall,
                    );
                  }
                }
                break;
              }

              case 'response.failed':
              case 'error': {
                hasStreamError = true;
                finishReason = createFinishReason('error');
                const errPayload = event.response?.error ??
                  event.error ?? {
                    code: event.code ?? null,
                    message: event.message ?? messages.errors.unknown,
                  };
                controller.enqueue({
                  type: 'error',
                  error: new MelaraAPIError({
                    message: errPayload.message ?? messages.errors.unknown,
                    url,
                    requestBodyValues: args,
                    statusCode: 200,
                    data: { error: errPayload },
                  }),
                });
                break;
              }

              default:
                break;
            }
          },

          flush(controller) {
            if (streamError != null) {
              finishReason = createFinishReason('error');
              controller.enqueue({ type: 'error', error: streamError });
            }

            for (const entry of toolCallsByItemId.values()) {
              if (entry.inputStarted && !entry.sent) {
                controller.enqueue({
                  type: 'tool-input-end',
                  id: entry.callId,
                });
                entry.inputStarted = false;
              }
            }

            for (const id of openReasoningIds) {
              controller.enqueue({ type: 'reasoning-end', id });
            }
            openReasoningIds.clear();

            for (const id of openTextIds) {
              controller.enqueue({ type: 'text-end', id });
            }
            openTextIds.clear();

            controller.enqueue({
              type: 'finish',
              finishReason,
              usage,
              providerMetadata: {
                melara: buildResponsesMetadata(finalResponse, usage),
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

function appendOutputItemContent(
  item: MelaraResponsesOutputItem,
  content: Array<LanguageModelV4Content>,
  onToolCall: () => void,
): void {
  switch (item.type) {
    case 'reasoning': {
      const summaryText = (item.summary ?? [])
        .map((part) => part.text ?? '')
        .filter(Boolean)
        .join('\n');
      const bodyText = (item.content ?? [])
        .map((part) => part.text ?? '')
        .filter(Boolean)
        .join('\n');
      const text = summaryText || bodyText;
      if (text || item.encrypted_content) {
        content.push({
          type: 'reasoning',
          text,
          ...(item.id || item.encrypted_content
            ? {
                providerMetadata: {
                  melara: {
                    ...(item.id ? { itemId: item.id } : {}),
                    ...(item.encrypted_content
                      ? { encrypted_content: item.encrypted_content }
                      : {}),
                  },
                },
              }
            : {}),
        });
      }
      break;
    }

    case 'message': {
      for (const part of item.content ?? []) {
        if (part.type === 'output_text' && part.text) {
          content.push({ type: 'text', text: part.text });
        }
        for (const annotation of part.annotations ?? []) {
          const source = mapResponsesAnnotation(annotation);
          if (source) {
            content.push(source);
          }
        }
      }
      break;
    }

    case 'function_call': {
      onToolCall();
      content.push({
        type: 'tool-call',
        toolCallId: item.call_id ?? item.id ?? generateId(),
        toolName: item.name ?? '',
        input: item.arguments ?? '{}',
      });
      break;
    }

    case 'mcp_approval_request': {
      const approvalId = item.id ?? generateId();
      content.push({
        type: 'tool-call',
        toolCallId: approvalId,
        toolName: item.name ?? 'mcp_tool',
        input: item.arguments ?? '{}',
        providerExecuted: true,
      });
      content.push({
        type: 'tool-approval-request',
        approvalId,
        toolCallId: approvalId,
      });
      break;
    }

    case 'image_generation_call': {
      if (item.result) {
        content.push({
          type: 'file',
          mediaType: `image/${item.output_format ?? 'png'}`,
          data: { type: 'data', data: item.result },
        });
      }
      break;
    }

    default:
      break;
  }
}

function mapResponsesAnnotation(
  annotation: MelaraResponsesAnnotation,
): LanguageModelV4Source | null {
  if (annotation.type === 'url_citation' && annotation.url) {
    return {
      type: 'source',
      sourceType: 'url',
      id: generateId(),
      url: annotation.url,
      title: annotation.title ?? '',
      providerMetadata: {
        melara: {
          startIndex: annotation.start_index ?? 0,
          endIndex: annotation.end_index ?? 0,
        },
      },
    };
  }
  if (
    annotation.type === 'file_citation' ||
    annotation.type === 'container_file_citation' ||
    annotation.type === 'file_path'
  ) {
    const filename = annotation.filename;
    return {
      type: 'source',
      sourceType: 'document',
      id: generateId(),
      mediaType: inferDocumentMediaType(filename),
      title: filename || annotation.file_id || annotation.type,
      ...(filename ? { filename } : {}),
      providerMetadata: {
        melara: {
          ...(annotation.file_id ? { fileId: annotation.file_id } : {}),
          ...(annotation.container_id
            ? { containerId: annotation.container_id }
            : {}),
          ...(annotation.index !== undefined
            ? { index: annotation.index }
            : {}),
        },
      },
    };
  }
  return null;
}

function mapResponsesUsage(usage: MelaraResponsesUsage): LanguageModelV4Usage {
  return computeTokenUsage({
    prompt_tokens: usage.input_tokens,
    completion_tokens: usage.output_tokens,
    prompt_tokens_details: usage.input_tokens_details,
    completion_tokens_details: usage.output_tokens_details,
  });
}

function mapResponsesFinishReason(
  response: MelaraResponsesSuccess,
  hasToolCall: boolean,
): LanguageModelV4FinishReason {
  if (response.status === 'failed') {
    return createFinishReason('error', response.status);
  }
  if (response.status === 'incomplete') {
    const reason = response.incomplete_details?.reason ?? undefined;
    if (reason === 'max_output_tokens') {
      return createFinishReason('length', reason);
    }
    if (reason === 'content_filter') {
      return createFinishReason('content-filter', reason);
    }
    return createFinishReason('other', reason);
  }
  if (hasToolCall) {
    return createFinishReason('tool-calls', response.status ?? 'completed');
  }
  return createFinishReason('stop', response.status ?? 'completed');
}

function buildResponsesMetadata(
  response: MelaraResponsesSuccess | undefined,
  usage: LanguageModelV4Usage,
): JSONObject {
  const promptTokens = usage.inputTokens.total ?? 0;
  const completionTokens = usage.outputTokens.total ?? 0;
  const usageRecord: JSONObject = {
    promptTokens,
    completionTokens,
    totalTokens:
      response?.usage?.total_tokens ?? promptTokens + completionTokens,
    ...(response?.usage?.cost != null ? { cost: response.usage.cost } : {}),
    ...(response?.usage?.input_tokens_details?.cached_tokens != null
      ? {
          promptTokensDetails: {
            cachedTokens: response.usage.input_tokens_details.cached_tokens,
          },
        }
      : {}),
    ...(response?.usage?.output_tokens_details?.reasoning_tokens != null
      ? {
          completionTokensDetails: {
            reasoningTokens:
              response.usage.output_tokens_details.reasoning_tokens,
          },
        }
      : {}),
    ...(response?.usage?.cost_details?.upstream_inference_cost != null
      ? {
          costDetails: {
            upstreamInferenceCost:
              response.usage.cost_details.upstream_inference_cost,
          },
        }
      : {}),
  };

  return {
    provider: response?.provider ?? '',
    ...(response?.id ? { responseId: response.id } : {}),
    usage: usageRecord,
  };
}

function mapResponsesToolChoice(
  toolChoice: NonNullable<LanguageModelV4CallOptions['toolChoice']>,
): unknown {
  switch (toolChoice.type) {
    case 'auto':
    case 'none':
    case 'required':
      return toolChoice.type;
    case 'tool':
      return { type: 'function', name: toolChoice.toolName };
  }
}

function mapResponsesProviderTool(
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
  const mappedArgs: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(tool.args ?? {})) {
    if (value !== undefined) {
      mappedArgs[camelToSnake(key)] = camelToSnakeValue(value);
    }
  }
  const keys = Object.keys(mappedArgs);
  if (keys.length === 0) {
    return { type: `${provider}:${toolName}` };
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
    type: `${provider}:${toolName}`,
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
