import type {
  RerankingModelV4,
  RerankingModelV4CallOptions,
  RerankingModelV4Result,
} from '@ai-sdk/provider';
import type { MelaraProviderPreferences } from '../types/melara-api-types';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import {
  combineHeaders,
  createJsonResponseHandler,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import { z } from 'zod/v4';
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

export type MelaraRerankingModelId = string;

export type MelaraRerankingSettings = {
  user?: string;
  provider?: MelaraProviderPreferences;
  guardrails?: string[];
  extraBody?: Record<string, unknown>;
};

type MelaraRerankingConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

const MelaraRerankResponseSchema = z
  .object({
    id: z.string().optional(),
    model: z.string().optional(),
    results: z.array(
      z
        .object({
          index: z.number().int().nonnegative(),
          relevance_score: z.number(),
        })
        .passthrough(),
    ),
  })
  .passthrough();

export class MelaraRerankingModel implements RerankingModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraRerankingModelId;
  readonly settings: MelaraRerankingSettings;
  private readonly config: MelaraRerankingConfig;

  constructor(
    modelId: MelaraRerankingModelId,
    settings: MelaraRerankingSettings,
    config: MelaraRerankingConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraRerankingModel,
  ): SerializedMelaraModel<MelaraRerankingSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraRerankingSettings>,
  ): MelaraRerankingModel {
    return new MelaraRerankingModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.reranking', data.config),
    );
  }

  async doRerank(
    options: RerankingModelV4CallOptions,
  ): Promise<RerankingModelV4Result> {
    const melaraOptions = (options.providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const body: Record<string, unknown> = {
      model: this.modelId,
      query: options.query,
      documents: options.documents.values,
      ...(options.topN !== undefined && { top_n: options.topN }),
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

    const { value, responseHeaders, rawValue } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({ path: '/rerank', modelId: this.modelId }),
        headers: combineHeaders(this.config.headers(), options.headers),
        body: withGuardrails(
          body,
          this.config.extraBody?.guardrails,
          this.settings.guardrails,
          this.settings.extraBody?.guardrails,
          melaraOptions.guardrails,
        ),
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraRerankResponseSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    return {
      ranking: value.results.map((item) => ({
        index: item.index,
        relevanceScore: item.relevance_score,
      })),
      warnings: [],
      response: {
        id: value.id,
        modelId: value.model ?? this.modelId,
        timestamp: new Date(),
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }
}
