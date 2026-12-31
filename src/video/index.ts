import type {
  Experimental_VideoModelV4,
  Experimental_VideoModelV4CallOptions,
  Experimental_VideoModelV4File,
  Experimental_VideoModelV4OperationStartResult,
  Experimental_VideoModelV4OperationStatusResult,
  Experimental_VideoModelV4Result,
  JSONValue,
  SharedV4Warning,
} from '@ai-sdk/provider';
import type { MelaraProviderPreferences } from '../types/melara-api-types';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import { APICallError, InvalidArgumentError } from '@ai-sdk/provider';
import {
  combineHeaders,
  convertBase64ToUint8Array,
  convertUint8ArrayToBase64,
  createBinaryResponseHandler,
  createJsonResponseHandler,
  getFromApi,
  isAbortError,
  postFormDataToApi,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import { z } from 'zod/v4';
import messages from '../locales/en.json';
import { melaraFailedResponseHandler } from '../schemas/error-response';
import { applyMergedProviderRouting } from '../utils/merge-provider-routing';
import { withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';

export type MelaraVideoModelId = string;

export type MelaraVideoSettings = {
  user?: string;
  provider?: MelaraProviderPreferences;
  guardrails?: string[];
  extraBody?: Record<string, unknown>;
  pollIntervalMs?: number;
  maxPollAttempts?: number;
};

type MelaraVideoConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

const TERMINAL_FAILURE_STATUSES = new Set([
  'failed',
  'error',
  'cancelled',
  'expired',
]);
const VIDEO_REFERENCE_MEDIA_TYPES = new Set([
  'video/mp4',
  'video/webm',
  'video/quicktime',
]);
const MAX_STATUS_GET_RETRIES = 2;

const MelaraVideoObjectSchema = z
  .object({
    id: z.string(),
    status: z.string().optional(),
    error: z
      .union([
        z.string(),
        z.object({ message: z.string().optional() }).passthrough(),
      ])
      .nullish(),
  })
  .passthrough();

function hasControlChar(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    if (value.charCodeAt(i) < 0x20) {
      return true;
    }
  }
  return false;
}

function encodeVideoId(rawId: string): string {
  if (!rawId || rawId === '.' || rawId === '..' || hasControlChar(rawId)) {
    throw new InvalidArgumentError({
      argument: 'operation',
      message: messages.errors.videoOperationInvalid,
    });
  }
  return encodeURIComponent(rawId);
}

function mediaExtension(mediaType: string): string {
  const mime = mediaType.split(';', 1)[0]?.trim().toLowerCase() ?? '';
  if (mime === 'image/jpeg') {
    return 'jpg';
  }
  if (mime === 'image/webp') {
    return 'webp';
  }
  if (mime === 'image/gif') {
    return 'gif';
  }
  if (mime === 'video/mp4') {
    return 'mp4';
  }
  if (mime === 'video/webm') {
    return 'webm';
  }
  if (mime === 'video/quicktime') {
    return 'mov';
  }
  return 'png';
}

function fileToBlob(file: Experimental_VideoModelV4File): Blob {
  if (file.type !== 'file') {
    throw new InvalidArgumentError({
      argument: 'image',
      message: messages.errors.videoOperationInvalid,
    });
  }
  const bytes =
    typeof file.data === 'string'
      ? convertBase64ToUint8Array(file.data)
      : file.data;
  return new Blob([new Uint8Array(bytes)], { type: file.mediaType });
}

function fileToReferenceUrl(file: Experimental_VideoModelV4File): string {
  if (file.type === 'url') {
    return file.url;
  }
  const base64 =
    typeof file.data === 'string'
      ? file.data
      : convertUint8ArrayToBase64(file.data);
  return `data:${file.mediaType};base64,${base64}`;
}

function withoutContentTypeHeader(
  headers: Record<string, string | undefined>,
): Record<string, string | undefined> {
  return Object.fromEntries(
    Object.entries(headers).filter(
      ([name]) => name.toLowerCase() !== 'content-type',
    ),
  );
}

function toNonRetryableError(
  err: unknown,
  url: string,
  videoId?: string,
): APICallError {
  if (isAbortError(err)) {
    throw err;
  }
  const suffix = videoId ? ` (videoId: ${videoId})` : '';
  if (APICallError.isInstance(err)) {
    const message =
      videoId && !err.message.includes(videoId)
        ? `${err.message}${suffix}`
        : err.message;
    const data = videoId
      ? typeof err.data === 'object' &&
        err.data !== null &&
        !Array.isArray(err.data)
        ? { ...(err.data as Record<string, unknown>), videoId }
        : err.data === undefined
          ? { videoId }
          : { videoId, detail: err.data }
      : err.data;
    return new APICallError({
      message,
      url: err.url,
      requestBodyValues: err.requestBodyValues,
      statusCode: err.statusCode,
      responseHeaders: err.responseHeaders,
      responseBody: err.responseBody,
      data,
      cause: err.cause ?? err,
      isRetryable: false,
    });
  }
  const baseMessage =
    err instanceof Error ? err.message : messages.errors.videoGenerationFailed;
  return new APICallError({
    message:
      videoId && !baseMessage.includes(videoId)
        ? `${baseMessage}${suffix}`
        : baseMessage,
    url,
    requestBodyValues: {},
    ...(videoId && { data: { videoId } }),
    cause: err,
    isRetryable: false,
  });
}

function serializeInputReference(ref: Experimental_VideoModelV4File) {
  const mime = ref.mediaType?.split(';', 1)[0]?.trim().toLowerCase() ?? '';
  if (VIDEO_REFERENCE_MEDIA_TYPES.has(mime)) {
    return {
      type: 'video_url' as const,
      video_url: { url: fileToReferenceUrl(ref) },
      media_type: mime,
    };
  }
  if (mime.startsWith('video/')) {
    throw new InvalidArgumentError({
      argument: 'inputReferences',
      message: messages.errors.videoReferenceMediaTypeRequired,
    });
  }
  return {
    type: 'image_url' as const,
    image_url: { url: fileToReferenceUrl(ref) },
  };
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(signal.reason ?? new Error(messages.errors.aborted));
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new Error(messages.errors.aborted));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export class MelaraVideoModel implements Experimental_VideoModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly maxVideosPerCall = 1;
  readonly modelId: MelaraVideoModelId;
  readonly settings: MelaraVideoSettings;
  private readonly config: MelaraVideoConfig;

  constructor(
    modelId: MelaraVideoModelId,
    settings: MelaraVideoSettings,
    config: MelaraVideoConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraVideoModel,
  ): SerializedMelaraModel<MelaraVideoSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraVideoSettings>,
  ): MelaraVideoModel {
    return new MelaraVideoModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.video', data.config),
    );
  }

  async doStart(
    options: Experimental_VideoModelV4CallOptions & { webhookUrl?: string },
  ): Promise<Experimental_VideoModelV4OperationStartResult> {
    const warnings: SharedV4Warning[] = [];
    const melaraOptions = (options.providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const frameImages = options.frameImages?.map((frame) => ({
      type: 'image_url' as const,
      image_url: { url: fileToReferenceUrl(frame.image) },
      frame_type: frame.frameType,
    }));
    const inputReferences = options.inputReferences?.map(
      serializeInputReference,
    );
    const baseBody: Record<string, unknown> = {
      model: this.modelId,
      ...(options.prompt !== undefined && { prompt: options.prompt }),
      ...(options.n !== undefined && { n: options.n }),
      ...(options.aspectRatio !== undefined && {
        aspect_ratio: options.aspectRatio,
      }),
      ...(options.resolution !== undefined && {
        resolution: options.resolution,
      }),
      ...(options.duration !== undefined && { seconds: options.duration }),
      ...(options.fps !== undefined && { fps: options.fps }),
      ...(options.seed !== undefined && { seed: options.seed }),
      ...(options.generateAudio !== undefined && {
        generate_audio: options.generateAudio,
      }),
      ...(options.webhookUrl !== undefined && {
        callback_url: options.webhookUrl,
      }),
      ...(frameImages &&
        frameImages.length > 0 && {
          frame_images: frameImages,
        }),
      ...(inputReferences &&
        inputReferences.length > 0 && {
          input_references: inputReferences,
        }),
      ...(this.settings.user !== undefined && { user: this.settings.user }),
      ...(this.settings.provider !== undefined && {
        provider: this.settings.provider,
      }),
      ...this.config.extraBody,
      ...this.settings.extraBody,
      ...melaraOptions,
    };
    const hasFrameOrReference =
      (Array.isArray(baseBody.frame_images) &&
        baseBody.frame_images.length > 0) ||
      (Array.isArray(baseBody.input_references) &&
        baseBody.input_references.length > 0);
    const hasInputReference =
      options.image !== undefined || baseBody.input_reference !== undefined;
    if (hasInputReference && hasFrameOrReference) {
      throw new InvalidArgumentError({
        argument: 'image',
        message: messages.errors.videoConflictingMediaInputs,
      });
    }
    applyMergedProviderRouting(
      baseBody,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      melaraOptions.provider,
    );
    const body = withGuardrails(
      baseBody,
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      melaraOptions.guardrails,
    );

    const hasBinaryImage = options.image?.type === 'file';
    const { value, responseHeaders } = await withRetryRule(() => {
      if (hasBinaryImage && options.image) {
        const formData = new FormData();
        for (const [key, val] of Object.entries(body)) {
          if (val === undefined || val === null) {
            continue;
          }
          formData.append(
            key,
            typeof val === 'object' ? JSON.stringify(val) : String(val),
          );
        }
        const ext =
          options.image.type === 'file'
            ? mediaExtension(options.image.mediaType)
            : 'png';
        formData.append(
          'input_reference',
          fileToBlob(options.image),
          `reference.${ext}`,
        );
        return postFormDataToApi({
          url: this.config.url({ path: '/videos', modelId: this.modelId }),
          headers: withoutContentTypeHeader(
            combineHeaders(this.config.headers(), options.headers),
          ),
          formData,
          failedResponseHandler: melaraFailedResponseHandler,
          successfulResponseHandler: createJsonResponseHandler(
            MelaraVideoObjectSchema,
          ),
          abortSignal: options.abortSignal,
          fetch: this.config.fetch,
        });
      }
      const jsonBody: Record<string, unknown> = {
        ...body,
        ...(options.image?.type === 'url' && {
          input_reference: options.image.url,
        }),
      };
      return postJsonToApi({
        url: this.config.url({ path: '/videos', modelId: this.modelId }),
        headers: combineHeaders(this.config.headers(), options.headers),
        body: jsonBody,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraVideoObjectSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      });
    });

    return {
      operation: { videoId: value.id },
      warnings,
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: responseHeaders as Record<string, string> | undefined,
      },
    };
  }

  async doStatus(options: {
    operation: JSONValue;
    abortSignal?: AbortSignal;
    headers?: Record<string, string | undefined>;
  }): Promise<Experimental_VideoModelV4OperationStatusResult> {
    const op =
      typeof options.operation === 'object' &&
      options.operation !== null &&
      !Array.isArray(options.operation)
        ? (options.operation as Record<string, unknown>)
        : undefined;
    const rawId = typeof op?.videoId === 'string' ? op.videoId : '';
    const encodedId = encodeVideoId(rawId);
    const statusUrl = this.config.url({
      path: `/videos/${encodedId}`,
      modelId: this.modelId,
    });

    const { value, responseHeaders } = await withRetryRule(() =>
      getFromApi({
        url: statusUrl,
        headers: combineHeaders(this.config.headers(), options.headers),
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraVideoObjectSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    const status = (value.status ?? '').toLowerCase();
    if (TERMINAL_FAILURE_STATUSES.has(status)) {
      const errorMsg =
        typeof value.error === 'string'
          ? value.error
          : (value.error?.message ?? messages.errors.videoGenerationFailed);
      return {
        status: 'error',
        error: errorMsg,
        response: {
          timestamp: new Date(),
          modelId: this.modelId,
          headers: responseHeaders,
        },
      };
    }

    if (status !== 'completed' && status !== 'succeeded') {
      return {
        status: 'pending',
        warnings: [],
        response: {
          timestamp: new Date(),
          modelId: this.modelId,
          headers: responseHeaders,
        },
      };
    }

    const contentUrl = this.config.url({
      path: `/videos/${encodedId}/content`,
      modelId: this.modelId,
    });
    const contentResult = await withRetryRule(() =>
      getFromApi({
        url: contentUrl,
        headers: combineHeaders(this.config.headers(), options.headers),
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createBinaryResponseHandler(),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );
    const mediaType =
      contentResult.responseHeaders?.['content-type']?.split(';')[0]?.trim() ||
      'video/mp4';

    return {
      status: 'completed',
      videos: [{ type: 'binary', data: contentResult.value, mediaType }],
      warnings: [],
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: contentResult.responseHeaders,
      },
    };
  }

  async doGenerate(
    options: Experimental_VideoModelV4CallOptions & { webhookUrl?: string },
  ): Promise<Experimental_VideoModelV4Result> {
    const start = await this.doStart(options);
    const pollIntervalMs = this.settings.pollIntervalMs ?? 2000;
    const maxAttempts = this.settings.maxPollAttempts ?? 300;
    const videosUrl = this.config.url({
      path: '/videos',
      modelId: this.modelId,
    });
    const op =
      typeof start.operation === 'object' &&
      start.operation !== null &&
      !Array.isArray(start.operation)
        ? (start.operation as Record<string, unknown>)
        : undefined;
    const videoId = typeof op?.videoId === 'string' ? op.videoId : undefined;

    try {
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        let status: Experimental_VideoModelV4OperationStatusResult;
        let getRetries = 0;
        while (true) {
          try {
            status = await this.doStatus({
              operation: start.operation,
              abortSignal: options.abortSignal,
              headers: options.headers,
            });
            break;
          } catch (err) {
            if (
              !isAbortError(err) &&
              APICallError.isInstance(err) &&
              err.isRetryable &&
              getRetries < MAX_STATUS_GET_RETRIES
            ) {
              getRetries += 1;
              await sleep(
                Math.min(pollIntervalMs, 500) * getRetries,
                options.abortSignal,
              );
              continue;
            }
            throw err;
          }
        }
        if (status.status === 'completed') {
          return {
            videos: status.videos,
            warnings: [...start.warnings, ...status.warnings],
            providerMetadata: status.providerMetadata,
            response: status.response,
          };
        }
        if (status.status === 'error') {
          throw new APICallError({
            message: status.error,
            url: videosUrl,
            requestBodyValues: {},
            statusCode: 500,
            responseHeaders: status.response.headers,
            ...(videoId && { data: { videoId } }),
            isRetryable: false,
          });
        }
        await sleep(pollIntervalMs, options.abortSignal);
      }
    } catch (err) {
      throw toNonRetryableError(err, videosUrl, videoId);
    }

    throw new APICallError({
      message: videoId
        ? `${messages.errors.videoPollTimeout} (videoId: ${videoId})`
        : messages.errors.videoPollTimeout,
      url: videosUrl,
      requestBodyValues: {},
      statusCode: 504,
      ...(videoId && { data: { videoId } }),
      isRetryable: false,
    });
  }
}
