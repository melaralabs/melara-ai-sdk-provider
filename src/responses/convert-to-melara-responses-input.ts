import type {
  LanguageModelV4Prompt,
  LanguageModelV4ToolResultOutput,
  LanguageModelV4ToolResultPart,
} from '@ai-sdk/provider';

import {
  getBase64FromDataUrl,
  getFileDataUrl,
  getFileUrl,
  getInputAudioData,
  normalizeAudioFormat,
} from '../chat/file-url-utils';
import { isUrl } from '../chat/is-url';
import locales from '../locales/en.json';
import { deterministicStringify } from '../utils/deterministic-stringify';

export type MelaraResponsesInputItem = Record<string, unknown>;

export function convertToMelaraResponsesInput(
  prompt: LanguageModelV4Prompt,
): MelaraResponsesInputItem[] {
  const items: MelaraResponsesInputItem[] = [];

  for (const message of prompt) {
    switch (message.role) {
      case 'system': {
        items.push({
          type: 'message',
          role: 'system',
          content: [{ type: 'input_text', text: message.content }],
        });
        break;
      }

      case 'user': {
        const contentParts: Array<Record<string, unknown>> = [];
        for (const part of message.content) {
          if (part.type === 'text') {
            contentParts.push({ type: 'input_text', text: part.text });
            continue;
          }
          if (part.type === 'file') {
            const mediaType = part.mediaType?.toLowerCase() ?? '';
            if (mediaType.startsWith('image/')) {
              const url = getFileUrl({
                part,
                defaultMediaType: 'image/jpeg',
              });
              contentParts.push({ type: 'input_image', image_url: url });
              continue;
            }
            if (mediaType.startsWith('audio/')) {
              const audio = getInputAudioData(part);
              contentParts.push({
                type: 'input_audio',
                data: audio.data,
                format: audio.format,
              });
              continue;
            }
            const fileUrl = getFileUrl({
              part,
              defaultMediaType: 'application/pdf',
            });
            const filename = String(
              part.providerOptions?.melara?.filename ?? part.filename ?? '',
            );
            if (
              isUrl({
                url: fileUrl,
                protocols: new Set(['http:', 'https:'] as const),
              })
            ) {
              contentParts.push({
                type: 'input_file',
                file_url: fileUrl,
                ...(filename ? { filename } : {}),
              });
            } else {
              contentParts.push({
                type: 'input_file',
                file_data: fileUrl,
                ...(filename ? { filename } : {}),
              });
            }
          }
        }
        items.push({
          type: 'message',
          role: 'user',
          content: contentParts,
        });
        break;
      }

      case 'assistant': {
        let textBuffer = '';
        const flushText = () => {
          if (textBuffer.length > 0) {
            items.push({
              type: 'message',
              role: 'assistant',
              content: [{ type: 'output_text', text: textBuffer }],
            });
            textBuffer = '';
          }
        };

        for (const part of message.content) {
          switch (part.type) {
            case 'text': {
              textBuffer += part.text;
              break;
            }
            case 'reasoning': {
              flushText();
              const melaraMeta = part.providerOptions?.melara as
                | Record<string, unknown>
                | undefined;
              const encryptedContent =
                typeof melaraMeta?.encrypted_content === 'string'
                  ? melaraMeta.encrypted_content
                  : undefined;
              const itemId =
                typeof melaraMeta?.itemId === 'string'
                  ? melaraMeta.itemId
                  : undefined;
              if (part.text.length > 0 || encryptedContent) {
                items.push({
                  type: 'reasoning',
                  ...(itemId ? { id: itemId } : {}),
                  summary:
                    part.text.length > 0
                      ? [{ type: 'summary_text', text: part.text }]
                      : [],
                  ...(encryptedContent
                    ? { encrypted_content: encryptedContent }
                    : {}),
                });
              }
              break;
            }
            case 'tool-call': {
              if (part.providerExecuted === true) {
                break;
              }
              flushText();
              items.push({
                type: 'function_call',
                call_id: part.toolCallId,
                name: part.toolName,
                arguments:
                  typeof part.input === 'string'
                    ? part.input
                    : deterministicStringify(part.input ?? {}),
              });
              break;
            }
            default:
              break;
          }
        }

        flushText();
        break;
      }

      case 'tool': {
        for (const part of message.content) {
          if (part.type === 'tool-approval-response') {
            items.push({
              type: 'mcp_approval_response',
              approval_request_id: part.approvalId,
              approve: part.approved,
              ...(part.reason !== undefined ? { reason: part.reason } : {}),
            });
            continue;
          }
          items.push({
            type: 'function_call_output',
            call_id: part.toolCallId,
            output: serializeToolResultOutput(part),
          });
        }
        break;
      }

      default:
        break;
    }
  }

  return items;
}

function serializeToolResultOutput(
  part: LanguageModelV4ToolResultPart,
): string | Array<Record<string, unknown>> {
  switch (part.output.type) {
    case 'text':
    case 'error-text':
      return part.output.value;
    case 'json':
    case 'error-json':
      return JSON.stringify(part.output.value);
    case 'execution-denied':
      return part.output.reason ?? locales.errors.toolExecutionDenied;
    case 'content':
      return mapToolResultContent(part.output.value);
  }
}

type ToolResultPart = Extract<
  LanguageModelV4ToolResultOutput,
  { type: 'content' }
>['value'][number];

function mapToolResultContent(
  parts: ReadonlyArray<ToolResultPart>,
): Array<Record<string, unknown>> {
  return parts.map((part) => {
    if (part.type === 'text') {
      return { type: 'input_text', text: part.text };
    }
    if (part.type === 'file') {
      const dataUrl = getFileDataUrl({
        data: part.data,
        mediaType: part.mediaType,
        defaultMediaType: 'application/octet-stream',
      });
      const mediaType = part.mediaType?.toLowerCase() ?? '';
      if (mediaType.startsWith('image/')) {
        return { type: 'input_image', image_url: dataUrl };
      }
      if (mediaType.startsWith('audio/')) {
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
            data: getBase64FromDataUrl(dataUrl),
            format,
          };
        }
      }
      return {
        type: 'input_file',
        file_data: dataUrl,
        ...(part.filename ? { filename: part.filename } : {}),
      };
    }
    return { type: 'input_text', text: JSON.stringify(part) };
  });
}
