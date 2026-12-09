import type {
  EmbeddingModelV4,
  SharedV4Headers,
  SharedV4ProviderMetadata,
} from '@ai-sdk/provider';
import type {
  MelaraEmbeddingModelId,
  MelaraEmbeddingSettings,
} from '../types/melara-embedding-settings';

import {
  combineHeaders,
  createJsonResponseHandler,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import {
  MelaraAPIError,
  melaraFailedResponseHandler,
} from '../schemas/error-response';
import { MelaraProviderMetadataSchema } from '../schemas/provider-metadata';
import { withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import { MelaraEmbeddingResponseSchema } from './schemas';

type MelaraEmbeddingConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
};

export class MelaraEmbeddingModel implements EmbeddingModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraEmbeddingModelId;
  readonly settings: MelaraEmbeddingSettings;
  readonly maxEmbeddingsPerCall = undefined;
  readonly supportsParallelCalls = true;

  private readonly config: MelaraEmbeddingConfig;

  constructor(
    modelId: MelaraEmbeddingModelId,
    settings: MelaraEmbeddingSettings,
    config: MelaraEmbeddingConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  async doEmbed(options: {
    values: Array<string>;
    abortSignal?: AbortSignal;
    headers?: Record<string, string | undefined>;
    providerOptions?: import('@ai-sdk/provider').SharedV4ProviderOptions;
  }): Promise<{
    embeddings: Array<Array<number>>;
    usage?: { tokens: number };
    providerMetadata?: SharedV4ProviderMetadata;
    response?: {
      headers?: SharedV4Headers;
      body?: unknown;
    };
    warnings: Array<import('@ai-sdk/provider').SharedV4Warning>;
  }> {
    const { values, abortSignal, headers, providerOptions } = options;

    const args = {
      model: this.modelId,
      input: values,
      user: this.settings.user,
      provider: this.settings.provider,
      ...this.config.extraBody,
      ...this.settings.extraBody,
      ...providerOptions?.melara,
    };

    const url = this.config.url({
      path: '/embeddings',
      modelId: this.modelId,
    });

    const { value: responseValue, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url,
        headers: combineHeaders(this.config.headers(), headers),
        body: withGuardrails(
          args,
          this.config.extraBody?.guardrails,
          this.settings.guardrails,
          this.settings.extraBody?.guardrails,
          providerOptions?.melara?.guardrails,
        ),
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraEmbeddingResponseSchema,
        ),
        abortSignal,
        fetch: this.config.fetch,
      }),
    );

    if ('error' in responseValue) {
      throw new MelaraAPIError({
        message: responseValue.error.message,
        url,
        requestBodyValues: args,
        statusCode: 200,
        responseHeaders,
        data: { error: responseValue.error },
      });
    }

    const sortedData = [...responseValue.data].sort(
      (a, b) => (a.index ?? 0) - (b.index ?? 0),
    );

    return {
      embeddings: sortedData.map((item) => item.embedding),
      usage: responseValue.usage
        ? { tokens: responseValue.usage.prompt_tokens }
        : undefined,
      providerMetadata: {
        melara: MelaraProviderMetadataSchema.parse({
          provider: responseValue.provider ?? '',
          usage: {
            promptTokens: responseValue.usage?.prompt_tokens ?? 0,
            completionTokens: 0,
            totalTokens: responseValue.usage?.total_tokens ?? 0,
            ...(responseValue.usage?.cost != null
              ? { cost: responseValue.usage.cost }
              : {}),
          },
        }),
      },
      response: {
        headers: responseHeaders,
        body: responseValue,
      },
      warnings: [],
    };
  }
}
