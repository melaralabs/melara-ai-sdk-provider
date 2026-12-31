import type {
  LanguageModelV4FilePart,
  SharedV4FileData,
} from '@ai-sdk/provider';
import type { MelaraAudioFormat } from '../types/melara-chat-completions-input';

import { convertUint8ArrayToBase64 } from '@ai-sdk/provider-utils';
import messages from '../locales/en.json';
import { MELARA_AUDIO_FORMATS } from '../types/melara-chat-completions-input';
import { isUrl } from './is-url';

export function buildFileDataUrl({
  data,
  mediaType,
  defaultMediaType,
}: {
  data: string | Uint8Array;
  mediaType?: string;
  defaultMediaType: string;
}): string {
  const resolvedMediaType = mediaType || defaultMediaType;

  if (data instanceof Uint8Array) {
    const base64 = convertUint8ArrayToBase64(data);
    return `data:${resolvedMediaType};base64,${base64}`;
  }

  const stringData = data.toString();

  if (
    isUrl({
      url: stringData,
      protocols: new Set(['http:', 'https:'] as const),
    })
  ) {
    return stringData;
  }

  return stringData.startsWith('data:')
    ? stringData
    : `data:${resolvedMediaType};base64,${stringData}`;
}

export function getFileUrl({
  part,
  defaultMediaType,
}: {
  part: LanguageModelV4FilePart;
  defaultMediaType: string;
}) {
  return getFileDataUrl({
    data: part.data,
    mediaType: part.mediaType,
    defaultMediaType,
  });
}

export function getFileDataUrl({
  data,
  mediaType,
  defaultMediaType,
}: {
  data: SharedV4FileData;
  mediaType?: string;
  defaultMediaType: string;
}): string {
  switch (data.type) {
    case 'data':
      return buildFileDataUrl({
        data: data.data,
        mediaType,
        defaultMediaType,
      });
    case 'url': {
      const url = data.url.toString();
      if (
        url.startsWith('data:') ||
        isUrl({
          url,
          protocols: new Set(['http:', 'https:'] as const),
        })
      ) {
        return url;
      }
      throw new Error(messages.errors.fileUrl);
    }
    case 'text': {
      const encoded = new TextEncoder().encode(data.text);
      return buildFileDataUrl({
        data: encoded,
        mediaType: mediaType || 'text/plain',
        defaultMediaType,
      });
    }
    case 'reference':
      throw new Error(messages.errors.fileReference);
  }

  const _exhaustiveCheck: never = data;
  return buildFileDataUrl({
    data: _exhaustiveCheck,
    mediaType,
    defaultMediaType,
  });
}

export function getMediaType(
  dataUrl: string,
  defaultMediaType: string,
): string {
  const match = dataUrl.match(/^data:([^;]+)/);
  return match ? (match[1] ?? defaultMediaType) : defaultMediaType;
}

export function getBase64FromDataUrl(dataUrl: string): string {
  if (dataUrl.length < 13 || dataUrl.slice(0, 5).toLowerCase() !== 'data:') {
    return dataUrl;
  }
  const commaIndex = dataUrl.indexOf(',');
  if (commaIndex === -1) {
    return dataUrl;
  }
  const header = dataUrl.slice(5, commaIndex);
  if (!header.toLowerCase().endsWith(';base64')) {
    return dataUrl;
  }
  return dataUrl.slice(commaIndex + 1);
}

export function isHttpImageUrl(url: string): boolean {
  return isUrl({ url, protocols: new Set(['http:', 'https:'] as const) });
}

export function getImageMediaType(
  url: string,
  defaultMediaType: string,
): string {
  if (url.startsWith('data:')) {
    return getMediaType(url, defaultMediaType);
  }
  const clean = url.split(/[?#]/, 1)[0]?.toLowerCase() ?? '';
  if (clean.endsWith('.png')) {
    return 'image/png';
  }
  if (clean.endsWith('.webp')) {
    return 'image/webp';
  }
  if (clean.endsWith('.gif')) {
    return 'image/gif';
  }
  if (clean.endsWith('.avif')) {
    return 'image/avif';
  }
  if (clean.endsWith('.svg')) {
    return 'image/svg+xml';
  }
  if (clean.endsWith('.jpg') || clean.endsWith('.jpeg')) {
    return 'image/jpeg';
  }
  return defaultMediaType;
}

export function inferDocumentMediaType(filename?: string): string {
  const clean = (filename ?? '').toLowerCase();
  if (clean.endsWith('.pdf')) {
    return 'application/pdf';
  }
  if (clean.endsWith('.txt')) {
    return 'text/plain';
  }
  if (clean.endsWith('.md')) {
    return 'text/markdown';
  }
  if (clean.endsWith('.json')) {
    return 'application/json';
  }
  if (clean.endsWith('.csv')) {
    return 'text/csv';
  }
  if (clean.endsWith('.html') || clean.endsWith('.htm')) {
    return 'text/html';
  }
  return 'application/octet-stream';
}

export function normalizeAudioFormat(
  mediaType?: string,
): MelaraAudioFormat | undefined {
  const base = (mediaType || 'audio/mpeg')
    .split(';', 1)[0]!
    .trim()
    .toLowerCase();
  const rawFormat = base.replace(/^audio\//, '');
  return MIME_TO_FORMAT[rawFormat];
}

/** MIME type to format mapping for normalization */
export const MIME_TO_FORMAT: Record<string, MelaraAudioFormat> = {
  // MP3 variants
  mpeg: 'mp3',
  mp3: 'mp3',
  // WAV variants
  'x-wav': 'wav',
  wave: 'wav',
  wav: 'wav',
  // OGG variants
  ogg: 'ogg',
  vorbis: 'ogg',
  // AAC variants
  aac: 'aac',
  'x-aac': 'aac',
  // M4A variants
  m4a: 'm4a',
  'x-m4a': 'm4a',
  mp4: 'm4a',
  // AIFF variants
  aiff: 'aiff',
  'x-aiff': 'aiff',
  // FLAC
  flac: 'flac',
  'x-flac': 'flac',
  // PCM variants
  pcm16: 'pcm16',
  pcm24: 'pcm24',
};

/**
 * Converts an audio file part to Melara's input_audio data format.
 *
 * This function extracts base64-encoded audio data from a file part and
 * normalizes the format to one of the supported Melara audio formats.
 *
 * @param part - The file part containing audio data. Must have a mediaType
 *   starting with "audio/" and contain either base64 data or a data URL.
 *
 * @returns An object with `data` (base64-encoded audio) and `format`
 *   suitable for use in Melara's `input_audio` field.
 *
 * @throws {Error} When audio is provided as an HTTP/HTTPS URL. Melara requires
 *   audio to be base64-encoded inline. The error message includes instructions for
 *   downloading and encoding the audio locally.
 *
 * @throws {Error} When the audio format is not supported.
 *
 * @example
 * ```ts
 * const audioData = getInputAudioData(filePart);
 * // Returns: { data: "base64string...", format: "mp3" }
 * ```
 */
export function getInputAudioData(part: LanguageModelV4FilePart): {
  data: string;
  format: MelaraAudioFormat;
} {
  const fileData = getFileUrl({
    part,
    defaultMediaType: 'audio/mpeg',
  });

  // Melara's input_audio doesn't support URLs directly
  if (
    isUrl({
      url: fileData,
      protocols: new Set(['http:', 'https:'] as const),
    })
  ) {
    throw new Error(messages.errors.audioUrl);
  }

  // Extract base64 data (handles both data URLs and raw base64)
  const data = getBase64FromDataUrl(fileData);

  const mediaType = part.mediaType || 'audio/mpeg';
  const format = normalizeAudioFormat(mediaType);

  if (format === undefined) {
    const supportedList = MELARA_AUDIO_FORMATS.join(', ');
    throw new Error(
      messages.errors.audioFormat
        .replace('{format}', mediaType)
        .replace('{supported}', supportedList),
    );
  }

  return { data, format };
}
