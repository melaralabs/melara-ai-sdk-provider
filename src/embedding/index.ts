import type {
  EmbeddingModelV4,
  SharedV4Headers,
  SharedV4ProviderMetadata,
} from '@ai-sdk/provider';
import type {
  MelaraEmbeddingModelId,
  MelaraEmbeddingSettings,
} from '../types/melara-embedding-settings';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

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
import { applyMergedProviderRouting } from '../utils/merge-provider-routing';
import { withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';
import { MelaraEmbeddingResponseSchema } from './schemas';

type MelaraEmbeddingConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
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

  static [WORKFLOW_SERIALIZE](
    model: MelaraEmbeddingModel,
  ): SerializedMelaraModel<MelaraEmbeddingSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraEmbeddingSettings>,
  ): MelaraEmbeddingModel {
    return new MelaraEmbeddingModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.embedding', data.config),
    );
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

    const melaraOptions = (providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const args: Record<string, unknown> = {
      model: this.modelId,
      input: values,
      user: this.settings.user,
      ...(this.settings.dimensions !== undefined && {
        dimensions: this.settings.dimensions,
      }),
      provider: this.settings.provider,
      ...this.config.extraBody,
      ...this.settings.extraBody,
      ...melaraOptions,
    };
    applyMergedProviderRouting(
      args,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      melaraOptions.provider,
    );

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
