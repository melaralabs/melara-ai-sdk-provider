import type {
  ImageModelV4,
  ImageModelV4CallOptions,
  ImageModelV4ProviderMetadata,
  ImageModelV4Usage,
  SharedV4Warning,
} from '@ai-sdk/provider';
import type {
  MelaraImageModelId,
  MelaraImageSettings,
} from '../types/melara-image-settings';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import {
  APICallError,
  InvalidArgumentError,
  NoContentGeneratedError,
} from '@ai-sdk/provider';
import {
  combineHeaders,
  convertBase64ToUint8Array,
  convertUint8ArrayToBase64,
  createBinaryResponseHandler,
  createJsonResponseHandler,
  DownloadError,
  getFromApi,
  isAbortError,
  postFormDataToApi,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import messages from '../locales/en.json';
import {
  MelaraAPIError,
  melaraFailedResponseHandler,
} from '../schemas/error-response';
import { applyMergedProviderRouting } from '../utils/merge-provider-routing';
import { neverRetry, withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';
import { MelaraImageResponseSchema } from './schemas';

type MelaraImageConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

export class MelaraImageModel implements ImageModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraImageModelId;
  readonly settings: MelaraImageSettings;
  readonly maxImagesPerCall = 10;
  readonly supportsFileInputs = true;
  readonly supportsMaskInputs = true;

  private readonly config: MelaraImageConfig;

  constructor(
    modelId: MelaraImageModelId,
    settings: MelaraImageSettings,
    config: MelaraImageConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraImageModel,
  ): SerializedMelaraModel<MelaraImageSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraImageSettings>,
  ): MelaraImageModel {
    return new MelaraImageModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.image', data.config),
    );
  }

  async doGenerate(options: ImageModelV4CallOptions): Promise<{
    images: Array<string>;
    warnings: Array<SharedV4Warning>;
    providerMetadata?: ImageModelV4ProviderMetadata;
    response: {
      timestamp: Date;
      modelId: string;
      headers: Record<string, string> | undefined;
    };
    usage?: ImageModelV4Usage;
  }> {
    const {
      prompt,
      n,
      size,
      aspectRatio,
      seed,
      files,
      mask,
      abortSignal,
      headers,
      providerOptions,
    } = options;

    const melaraOptions =
      (providerOptions?.melara as Record<string, unknown>) || {};

    const warnings: SharedV4Warning[] = [];

    const isEdit =
      mask !== undefined || (files !== undefined && files.length > 0);
    if (isEdit && files && files.length > 16) {
      throw new InvalidArgumentError({
        argument: 'files',
        message: messages.errors.imageEditLimit,
      });
    }

    const body: Record<string, unknown> = {
      model: this.modelId,
      prompt: prompt ?? '',
      ...(n !== undefined && { n }),
      ...(size !== undefined && { size }),
      ...(aspectRatio !== undefined && { aspect_ratio: aspectRatio }),
      ...(seed !== undefined && { seed }),
      ...(this.settings.user !== undefined && { user: this.settings.user }),
      ...(this.settings.provider !== undefined && {
        provider: this.settings.provider,
      }),
      ...this.config.extraBody,
      ...this.settings.extraBody,
      ...melaraOptions,
    };
    applyMergedProviderRouting(
      body,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      melaraOptions.provider,
    );
    const mergedBody = withGuardrails(
      body,
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      providerOptions?.melara?.guardrails,
    );

    const hasUrlOnlyFiles =
      isEdit &&
      mask === undefined &&
      files !== undefined &&
      files.length > 0 &&
      files.every((f) => f.type === 'url');

    if (hasUrlOnlyFiles && files) {
      const allCanonicalDataUrls = files.every(
        (f) => f.type === 'url' && isInlineImageDataUrl(f.url),
      );
      if (!allCanonicalDataUrls) {
        throw new InvalidArgumentError({
          argument: 'files',
          message: messages.errors.imageEditUrlUnsupported,
        });
      }
    }

    const { value: responseValue, responseHeaders } = await withRetryRule(
      () => {
        if (isEdit && !hasUrlOnlyFiles) {
          const formData = buildImageEditFormData(mergedBody, files, mask);
          const editHeaders = withoutContentTypeHeader(
            combineHeaders(this.config.headers(), headers),
          );
          return postFormDataToApi({
            url: this.config.url({
              path: '/images/edits',
              modelId: this.modelId,
            }),
            headers: editHeaders,
            formData,
            failedResponseHandler: melaraFailedResponseHandler,
            successfulResponseHandler: createJsonResponseHandler(
              MelaraImageResponseSchema,
            ),
            abortSignal,
            fetch: this.config.fetch,
          });
        }
        const requestBody = hasUrlOnlyFiles
          ? {
              ...mergedBody,
              response_format: 'b64_json',
              images: files.map((f) => ({
                image_url: f.type === 'url' ? f.url : '',
              })),
            }
          : mergedBody;
        return postJsonToApi({
          url: this.config.url({
            path: isEdit ? '/images/edits' : '/images/generations',
            modelId: this.modelId,
          }),
          headers: combineHeaders(this.config.headers(), headers),
          body: requestBody,
          failedResponseHandler: melaraFailedResponseHandler,
          successfulResponseHandler: createJsonResponseHandler(
            MelaraImageResponseSchema,
          ),
          abortSignal,
          fetch: this.config.fetch,
        });
      },
    );

    if (!responseValue.data || responseValue.data.length === 0) {
      throw new NoContentGeneratedError({
        message: messages.errors.noImages,
      });
    }

    const images: string[] = [];
    for (const item of responseValue.data) {
      if (item.b64_json) {
        images.push(item.b64_json);
      } else if (item.url) {
        const url = item.url;
        const value = await neverRetry(() =>
          downloadImage(url, abortSignal, this.config.fetch),
        );
        images.push(convertUint8ArrayToBase64(value));
      } else {
        throw new NoContentGeneratedError({
          message: messages.errors.noImages,
        });
      }
    }

    const usage: ImageModelV4Usage | undefined = responseValue.usage
      ? {
          inputTokens: responseValue.usage.prompt_tokens,
          outputTokens: responseValue.usage.completion_tokens,
          totalTokens: responseValue.usage.total_tokens,
        }
      : undefined;

    const hasSignedMeta =
      responseValue.expires_at != null ||
      responseValue.data.some(
        (item) => item.url != null || item.media_type != null,
      );
    const providerMetadata: ImageModelV4ProviderMetadata | undefined =
      hasSignedMeta
        ? {
            melara: {
              images: responseValue.data.map((item) => ({
                ...(item.url != null && { url: item.url }),
                ...(item.media_type != null && { media_type: item.media_type }),
              })),
              ...(responseValue.expires_at != null && {
                expires_at: responseValue.expires_at,
              }),
            },
          }
        : undefined;

    return {
      images,
      warnings,
      ...(providerMetadata && { providerMetadata }),
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: responseHeaders as Record<string, string> | undefined,
      },
      usage,
    };
  }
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

function imageFileToBlob(
  file: NonNullable<ImageModelV4CallOptions['mask']>,
): Blob {
  if (file.type !== 'file') {
    throw new InvalidArgumentError({
      argument: 'files',
      message: messages.errors.imageEditInvalidInput,
    });
  }
  const bytes =
    typeof file.data === 'string'
      ? convertBase64ToUint8Array(file.data)
      : file.data;
  return new Blob([new Uint8Array(bytes)], { type: file.mediaType });
}

const INLINE_IMAGE_TYPES = new Set(['png', 'jpeg', 'gif', 'webp']);

function isInlineImageDataUrl(value: string): boolean {
  const commaIndex = value.indexOf(',');
  if (commaIndex <= 0) {
    return false;
  }
  const prefix = value.slice(0, commaIndex);
  const encoded = value.slice(commaIndex + 1);
  if (!prefix.startsWith('data:image/') || !prefix.endsWith(';base64')) {
    return false;
  }
  const imageType = prefix.slice('data:image/'.length, -';base64'.length);
  if (!INLINE_IMAGE_TYPES.has(imageType) || !encoded) {
    return false;
  }
  try {
    return (
      convertUint8ArrayToBase64(convertBase64ToUint8Array(encoded)) === encoded
    );
  } catch {
    return false;
  }
}

function imageExtension(mediaType: string): string {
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
  return 'png';
}

function buildImageEditFormData(
  body: Record<string, unknown>,
  files: ImageModelV4CallOptions['files'],
  mask: ImageModelV4CallOptions['mask'],
): FormData {
  const formData = new FormData();
  for (const [key, value] of Object.entries(body)) {
    if (value === undefined || value === null) {
      continue;
    }
    if (Array.isArray(value)) {
      for (const item of value) {
        formData.append(
          `${key}[]`,
          typeof item === 'object' ? JSON.stringify(item) : String(item),
        );
      }
    } else {
      formData.append(
        key,
        typeof value === 'object' ? JSON.stringify(value) : String(value),
      );
    }
  }
  if (files && files.length > 0) {
    const fieldName = files.length === 1 ? 'image' : 'image[]';
    for (let i = 0; i < files.length; i++) {
      const file = files[i]!;
      const blob = imageFileToBlob(file);
      const ext = file.type === 'file' ? imageExtension(file.mediaType) : 'png';
      formData.append(fieldName, blob, `image_${i}.${ext}`);
    }
  }
  if (mask) {
    const blob = imageFileToBlob(mask);
    const ext = mask.type === 'file' ? imageExtension(mask.mediaType) : 'png';
    formData.append('mask', blob, `mask.${ext}`);
  }
  return formData;
}

// Download and network failures carry the response-supplied URL and the transport's own text in their messages, so the
// public message is canonical while the original error stays reachable as the cause.
async function downloadImage(
  url: string,
  abortSignal: AbortSignal | undefined,
  fetch: typeof globalThis.fetch | undefined,
): Promise<Uint8Array> {
  try {
    const { value } = await getFromApi({
      url,
      validateUrl: true,
      successfulResponseHandler: createBinaryResponseHandler(),
      failedResponseHandler: melaraFailedResponseHandler,
      abortSignal,
      fetch,
    });
    return value;
  } catch (error) {
    if (isAbortError(error) || error instanceof MelaraAPIError) {
      throw error;
    }
    if (APICallError.isInstance(error)) {
      throw new APICallError({
        message: messages.errors.imageDownload,
        url: error.url,
        requestBodyValues: error.requestBodyValues,
        statusCode: error.statusCode,
        responseHeaders: error.responseHeaders,
        responseBody: error.responseBody,
        isRetryable: error.isRetryable,
        data: error.data,
        cause: error,
      });
    }
    const download = DownloadError.isInstance(error) ? error : undefined;
    throw new DownloadError({
      url: download?.url ?? url,
      statusCode: download?.statusCode,
      statusText: download?.statusText,
      message: messages.errors.imageDownload,
      cause: error,
    });
  }
}
