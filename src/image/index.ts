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

import {
  APICallError,
  NoContentGeneratedError,
  UnsupportedFunctionalityError,
} from '@ai-sdk/provider';
import {
  combineHeaders,
  convertUint8ArrayToBase64,
  createBinaryResponseHandler,
  createJsonResponseHandler,
  DownloadError,
  getFromApi,
  isAbortError,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import messages from '../locales/en.json';
import {
  MelaraAPIError,
  melaraFailedResponseHandler,
} from '../schemas/error-response';
import { neverRetry, withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import { MelaraImageResponseSchema } from './schemas';

type MelaraImageConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
};

export class MelaraImageModel implements ImageModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraImageModelId;
  readonly settings: MelaraImageSettings;
  readonly maxImagesPerCall = 10;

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

    if (mask !== undefined || (files !== undefined && files.length > 0)) {
      throw new UnsupportedFunctionalityError({
        functionality: messages.errors.imageEditing,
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

    const { value: responseValue, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({
          path: '/images/generations',
          modelId: this.modelId,
        }),
        headers: combineHeaders(this.config.headers(), headers),
        body: withGuardrails(
          body,
          this.config.extraBody?.guardrails,
          this.settings.guardrails,
          this.settings.extraBody?.guardrails,
          providerOptions?.melara?.guardrails,
        ),
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraImageResponseSchema,
        ),
        abortSignal,
        fetch: this.config.fetch,
      }),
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

    return {
      images,
      warnings,
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: responseHeaders as Record<string, string> | undefined,
      },
      usage,
    };
  }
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
