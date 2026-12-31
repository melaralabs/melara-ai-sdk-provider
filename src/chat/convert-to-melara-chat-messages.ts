import type {
  LanguageModelV4FilePart,
  LanguageModelV4Prompt,
  LanguageModelV4TextPart,
  LanguageModelV4ToolResultOutput,
  LanguageModelV4ToolResultPart,
  SharedV4ProviderMetadata,
} from '@ai-sdk/provider';
import type { ReasoningDetailUnion } from '../schemas/reasoning-details';
import type {
  ChatCompletionContentPart,
  ChatCompletionContentPartText,
  MelaraChatCompletionsInput,
} from '../types/melara-chat-completions-input';

import locales from '../locales/en.json';
import { DEFAULT_REASONING_FORMAT, ReasoningFormat } from '../schemas/format';
import { MelaraProviderOptionsSchema } from '../schemas/provider-metadata';
import { ReasoningDetailType } from '../schemas/reasoning-details';
import { deterministicStringify } from '../utils/deterministic-stringify';
import { ReasoningDetailsDuplicateTracker } from '../utils/reasoning-details-duplicate-tracker';
import {
  getBase64FromDataUrl,
  getFileDataUrl,
  getFileUrl,
  getInputAudioData,
  normalizeAudioFormat,
} from './file-url-utils';
import { isUrl } from './is-url';

// Type for Melara Cache Control following Anthropic's pattern
export type MelaraCacheControl = { type: 'ephemeral' };

function getCacheControl(
  providerMetadata: SharedV4ProviderMetadata | undefined,
): MelaraCacheControl | undefined {
  const anthropic = providerMetadata?.anthropic;
  const melara = providerMetadata?.melara;

  // Allow both cacheControl and cache_control:
  return (melara?.cacheControl ??
    melara?.cache_control ??
    anthropic?.cacheControl ??
    anthropic?.cache_control) as MelaraCacheControl | undefined;
}

export function convertToMelaraChatMessages(
  prompt: LanguageModelV4Prompt,
): MelaraChatCompletionsInput {
  const messages: MelaraChatCompletionsInput = [];

  // Track reasoning_details across all messages in this conversion to prevent duplicates.
  // This fixes issue #254 where the same reasoning ID appears in multiple
  // assistant messages during multi-turn conversations, causing the API
  // to reject the request with "Duplicate item found with id" error.
  const reasoningDetailsTracker = new ReasoningDetailsDuplicateTracker();

  for (const { role, content, providerOptions } of prompt) {
    switch (role) {
      case 'system': {
        const cacheControl = getCacheControl(providerOptions);
        messages.push({
          role: 'system',
          content: [
            {
              type: 'text' as const,
              text: content,
              ...(cacheControl && { cache_control: cacheControl }),
            },
          ],
        });
        break;
      }

      case 'user': {
        if (content.length === 1 && content[0]?.type === 'text') {
          const cacheControl =
            getCacheControl(content[0].providerOptions) ??
            getCacheControl(providerOptions);
          const contentWithCacheControl: string | ChatCompletionContentPart[] =
            cacheControl
              ? [
                  {
                    type: 'text',
                    text: content[0].text,
                    cache_control: cacheControl,
                  },
                ]
              : content[0].text;
          messages.push({
            role: 'user',
            content: contentWithCacheControl,
          });
          break;
        }

        // Get message level cache control
        const messageCacheControl = getCacheControl(providerOptions);

        // Find the index of the last text part for applying message-level cache control
        let lastTextPartIndex = -1;
        for (let i = content.length - 1; i >= 0; i--) {
          if (content[i]?.type === 'text') {
            lastTextPartIndex = i;
            break;
          }
        }

        const contentParts: ChatCompletionContentPart[] = content.map(
          (part: LanguageModelV4TextPart | LanguageModelV4FilePart, index) => {
            const isLastTextPart =
              part.type === 'text' && index === lastTextPartIndex;
            const partCacheControl = getCacheControl(part.providerOptions);

            const cacheControl =
              part.type === 'text'
                ? (partCacheControl ??
                  (isLastTextPart ? messageCacheControl : undefined))
                : partCacheControl;

            switch (part.type) {
              case 'text':
                return {
                  type: 'text' as const,
                  text: part.text,
                  ...(cacheControl && { cache_control: cacheControl }),
                };
              case 'file': {
                const lowerMediaType = part.mediaType?.toLowerCase();
                if (lowerMediaType?.startsWith('image/')) {
                  const url = getFileUrl({
                    part,
                    defaultMediaType: 'image/jpeg',
                  });
                  const rawDetail =
                    part.providerOptions?.melara?.detail ??
                    part.providerOptions?.melara?.imageDetail;
                  const detail =
                    rawDetail === 'auto' ||
                    rawDetail === 'low' ||
                    rawDetail === 'high' ||
                    rawDetail === 'original'
                      ? rawDetail
                      : undefined;
                  return {
                    type: 'image_url' as const,
                    image_url: {
                      url,
                      ...(detail && { detail }),
                    },
                    ...(cacheControl && { cache_control: cacheControl }),
                  };
                }

                if (lowerMediaType?.startsWith('video/')) {
                  const url = getFileUrl({
                    part,
                    defaultMediaType: 'video/mp4',
                  });
                  const rawProcessing =
                    part.providerOptions?.melara?.videoProcessing ??
                    part.providerOptions?.melara?.processing;
                  const processing =
                    rawProcessing === 'agentic' || rawProcessing === 'static'
                      ? rawProcessing
                      : undefined;
                  return {
                    type: 'video_url' as const,
                    video_url: {
                      url,
                      ...(processing && { processing }),
                    },
                    ...(cacheControl && { cache_control: cacheControl }),
                  };
                }

                if (lowerMediaType?.startsWith('audio/')) {
                  return {
                    type: 'input_audio' as const,
                    input_audio: getInputAudioData(part),
                    ...(cacheControl && { cache_control: cacheControl }),
                  };
                }

                const fileName = String(
                  part.providerOptions?.melara?.filename ?? part.filename ?? '',
                );

                const fileData = getFileUrl({
                  part,
                  defaultMediaType: 'application/pdf',
                });

                if (
                  isUrl({
                    url: fileData,
                    protocols: new Set(['http:', 'https:'] as const),
                  })
                ) {
                  return {
                    type: 'file' as const,
                    file: {
                      filename: fileName,
                      file_data: fileData,
                    },
                    ...(cacheControl && { cache_control: cacheControl }),
                  } satisfies ChatCompletionContentPart;
                }

                return {
                  type: 'file' as const,
                  file: {
                    filename: fileName,
                    file_data: fileData,
                  },
                  ...(cacheControl && { cache_control: cacheControl }),
                } satisfies ChatCompletionContentPart;
              }
              default: {
                return {
                  type: 'text' as const,
                  text: '',
                  ...(cacheControl && { cache_control: cacheControl }),
                };
              }
            }
          },
        );

        // For multi-part messages, don't add cache_control at the root level
        messages.push({
          role: 'user',
          content: contentParts,
        });

        break;
      }

      case 'assistant': {
        let text = '';
        let hasAssistantPartCacheControl = false;
        const assistantTextParts: ChatCompletionContentPartText[] = [];
        let reasoning = '';
        const toolCalls: Array<{
          id: string;
          type: 'function';
          function: { name: string; arguments: string };
        }> = [];

        for (const part of content) {
          switch (part.type) {
            case 'text': {
              text += part.text;
              const partCacheControl = getCacheControl(part.providerOptions);
              if (partCacheControl) {
                hasAssistantPartCacheControl = true;
              }
              assistantTextParts.push({
                type: 'text',
                text: part.text,
                ...(partCacheControl && { cache_control: partCacheControl }),
              });
              break;
            }
            case 'tool-call': {
              if (part.providerExecuted === true) {
                break;
              }
              toolCalls.push({
                id: part.toolCallId,
                type: 'function',
                function: {
                  name: part.toolName,
                  arguments: deterministicStringify(part.input ?? {}),
                },
              });
              break;
            }
            case 'reasoning': {
              reasoning += part.text;
              break;
            }
            case 'file':
              break;
            default: {
              break;
            }
          }
        }

        // Check message-level providerOptions for preserved reasoning_details and annotations
        const parsedProviderOptions =
          MelaraProviderOptionsSchema.safeParse(providerOptions);
        const messageReasoningDetails = parsedProviderOptions.success
          ? parsedProviderOptions.data?.melara?.reasoning_details
          : undefined;
        const messageAnnotations = parsedProviderOptions.success
          ? parsedProviderOptions.data?.melara?.annotations
          : undefined;

        // Use message-level reasoning_details if available, otherwise find from parts
        // Priority: message-level > first tool call > first reasoning part
        // This prevents duplicate thinking blocks when Claude makes parallel tool calls
        //
        // NOTE: treat an empty array as a meaningful signal , some providers (e.g.
        // DeepSeek V4) return `reasoning_details: []` on turns where they produced no
        // visible reasoning tokens, and they expect to receive that empty array back in
        // subsequent turns to maintain the conversation state.  Falling back to
        // `findFirstReasoningDetails` when the array exists-but-is-empty would silently
        // drop this signal and cause those providers to error on follow-up requests.
        const candidateReasoningDetails =
          messageReasoningDetails && Array.isArray(messageReasoningDetails)
            ? messageReasoningDetails
            : findFirstReasoningDetails(content);

        // Strip reasoning.text entries that would cause signature errors
        // when sent back to the upstream provider.
        //
        // Anthropic (issue #423): Uses an explicit `signature` field on
        // reasoning.text entries. When the signature is lost during message
        // serialization, custom pruning, or DB storage, sending the entry
        // back causes "Invalid signature in thinking block".
        //
        // Google Gemini (issue #418): Does NOT use the SDK `signature`
        // field, but Google internally signs thought tokens. When
        // reasoning text is modified during roundtripping (serialization,
        // encoding changes, field reordering), Google rejects with
        // "Corrupted thought signature". Since the SDK cannot verify
        // whether the text is intact, Gemini reasoning.text entries are
        // always stripped on roundtrip , the encrypted reasoning blob
        // (reasoning.encrypted) handles multi-turn continuity instead.
        //
        // Other reasoning formats and non-text detail types
        // pass through unchanged.
        //
        // This runs BEFORE deduplication so that signatureless entries are
        // never registered in the tracker , otherwise a signatureless entry
        // in an earlier turn would suppress a valid signed copy in a later turn.
        let finalReasoningDetails: ReasoningDetailUnion[] | undefined;
        if (candidateReasoningDetails) {
          const validDetails = candidateReasoningDetails.filter((detail) => {
            if (detail.type !== ReasoningDetailType.Text) {
              return true;
            }
            const format = detail.format ?? DEFAULT_REASONING_FORMAT;
            if (
              format !== ReasoningFormat.AnthropicClaudeV1 &&
              format !== ReasoningFormat.GoogleGeminiV1
            ) {
              return true;
            }
            return !!detail.signature;
          });

          if (validDetails.length < candidateReasoningDetails.length) {
            // Respect the AI SDK's warning suppression system.
            // When false, warnings are fully suppressed.
            // When a function, the app has a custom handler , suppress
            // console output since our plain-text warning doesn't match
            // the structured format the handler expects.
            const logger = globalThis.AI_SDK_LOG_WARNINGS;
            if (logger !== false && typeof logger !== 'function') {
              // biome-ignore lint/suspicious/noConsole: intentional warning for stripped reasoning data
              console.warn(locales.warnings.missingSignatures);
            }
          }

          // Deduplicate reasoning_details across all messages to prevent
          // "Duplicate item found with id" errors in multi-turn conversations.
          // upsert() returns true only for NEW details (not seen before and has valid key).
          // Details without valid keys or duplicates are skipped.
          const uniqueDetails: ReasoningDetailUnion[] = [];
          for (const detail of validDetails) {
            if (reasoningDetailsTracker.upsert(detail)) {
              uniqueDetails.push(detail);
            }
          }
          // Preserve the empty-array signal: when candidateReasoningDetails existed but
          // all entries were duplicate or signature-stripped, still emit [] so downstream
          // providers that require the field (e.g. DeepSeek) receive it.
          finalReasoningDetails = uniqueDetails;
        }

        // Only include reasoning text if we have valid, non-empty reasoning_details.
        // When providerMetadata is lost during message serialization or
        // custom pruning (e.g., stripping providerOptions from reasoning
        // parts), or when switching between models mid-conversation,
        // reasoning text may exist without corresponding reasoning_details.
        // Sending reasoning without reasoning_details causes the API to
        // construct thinking blocks without valid signatures, which
        // Anthropic rejects with "Invalid signature in thinking block"
        // (issue #423).
        //
        // Note: an empty finalReasoningDetails ([]) means the provider explicitly
        // returned no reasoning tokens this turn , do not send reasoning text in
        // that case either.
        const effectiveReasoning =
          reasoning && finalReasoningDetails && finalReasoningDetails.length > 0
            ? reasoning
            : undefined;

        messages.push({
          role: 'assistant',
          content: hasAssistantPartCacheControl
            ? assistantTextParts
            : text || null,
          tool_calls: toolCalls.length > 0 ? toolCalls : undefined,
          reasoning: effectiveReasoning,
          reasoning_details: finalReasoningDetails,
          annotations: messageAnnotations,
          cache_control: getCacheControl(providerOptions),
        });

        break;
      }

      case 'tool': {
        for (const toolResponse of content) {
          // Skip tool approval responses - only process tool results
          if (toolResponse.type === 'tool-approval-response') {
            continue;
          }
          const content = getToolResultContent(toolResponse);

          messages.push({
            role: 'tool',
            tool_call_id: toolResponse.toolCallId,
            content,
            name: toolResponse.toolName,
            cache_control:
              getCacheControl(providerOptions) ??
              getCacheControl(toolResponse.providerOptions),
          });
        }
        break;
      }

      default: {
        break;
      }
    }
  }

  return messages;
}

function getToolResultContent(
  input: LanguageModelV4ToolResultPart,
): string | ChatCompletionContentPart[] {
  switch (input.output.type) {
    case 'text':
    case 'error-text':
      return input.output.value;
    case 'json':
    case 'error-json':
      return JSON.stringify(input.output.value);
    case 'content':
      return mapToolResultContentParts(input.output.value);
    case 'execution-denied':
      return input.output.reason ?? locales.errors.toolExecutionDenied;
  }
}

type ToolResultContentPart = Extract<
  LanguageModelV4ToolResultOutput,
  { type: 'content' }
>['value'][number];

function mapToolResultContentParts(
  parts: ReadonlyArray<ToolResultContentPart>,
): ChatCompletionContentPart[] {
  return parts.map((part): ChatCompletionContentPart => {
    switch (part.type) {
      case 'text':
        return { type: 'text', text: part.text };

      case 'file': {
        const dataUrl = getFileDataUrl({
          data: part.data,
          mediaType: part.mediaType,
          defaultMediaType: 'application/octet-stream',
        });

        const lowerMediaType = part.mediaType?.toLowerCase();
        if (lowerMediaType?.startsWith('image/')) {
          return {
            type: 'image_url',
            image_url: { url: dataUrl },
          };
        }

        if (lowerMediaType?.startsWith('video/')) {
          return {
            type: 'video_url',
            video_url: { url: dataUrl },
          };
        }

        if (lowerMediaType?.startsWith('audio/')) {
          if (
            isUrl({
              url: dataUrl,
              protocols: new Set(['http:', 'https:'] as const),
            })
          ) {
            throw new Error(locales.errors.audioUrl);
          }
          const format = normalizeAudioFormat(part.mediaType);
          if (format !== undefined) {
            return {
              type: 'input_audio',
              input_audio: {
                data: getBase64FromDataUrl(dataUrl),
                format,
              },
            };
          }
        }

        return {
          type: 'file',
          file: {
            filename: part.filename ?? '',
            file_data: dataUrl,
          },
        };
      }

      case 'custom':
        return { type: 'text', text: JSON.stringify(part) };

      default: {
        const _exhaustiveCheck: never = part;
        return { type: 'text', text: JSON.stringify(_exhaustiveCheck) };
      }
    }
  });
}

/**
 * Find the first reasoning_details from content parts.
 * Priority: tool calls (complete accumulated data) > reasoning parts (delta data)
 *
 * This prevents duplicate thinking blocks when Claude makes parallel tool calls,
 * as each tool call may have the same reasoning_details attached.
 */
function findFirstReasoningDetails(
  content: Array<{
    type: string;
    providerOptions?: Record<string, unknown>;
  }>,
): ReasoningDetailUnion[] | undefined {
  // First, try tool calls - they have complete accumulated reasoning_details
  for (const part of content) {
    if (part.type === 'tool-call') {
      const parsed = MelaraProviderOptionsSchema.safeParse(
        part.providerOptions,
      );
      if (
        parsed.success &&
        parsed.data?.melara?.reasoning_details &&
        parsed.data.melara.reasoning_details.length > 0
      ) {
        return parsed.data.melara.reasoning_details;
      }
    }
  }

  // Fall back to reasoning parts - they have delta reasoning_details
  for (const part of content) {
    if (part.type === 'reasoning') {
      const parsed = MelaraProviderOptionsSchema.safeParse(
        part.providerOptions,
      );
      if (
        parsed.success &&
        parsed.data?.melara?.reasoning_details &&
        parsed.data.melara.reasoning_details.length > 0
      ) {
        return parsed.data.melara.reasoning_details;
      }
    }
  }

  return undefined;
}
