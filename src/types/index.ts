import type { LanguageModelV4, LanguageModelV4Prompt } from '@ai-sdk/provider';

export type { LanguageModelV4, LanguageModelV4Prompt };
export type {
  FileAnnotation,
  MelaraProviderMetadata,
} from '../schemas/provider-metadata';
export type { ReasoningDetailUnion } from '../schemas/reasoning-details';

export { ReasoningDetailType } from '../schemas/reasoning-details';
export * from './melara-audio-settings';
export * from './melara-chat-settings';
export * from './melara-embedding-settings';
export * from './melara-image-settings';
export * from './melara-responses-settings';
export * from './melara-server-tools';

export type MelaraProviderOptions = {
  models?: string[];

  /**
   * Reasoning controls. Set `enabled: false` or `exclude: true` on their own,
   * or pass `effort` or `max_tokens`.
   */
  reasoning?: {
    enabled?: boolean;
    exclude?: boolean;
    max_tokens?: number;
    effort?: 'max' | 'xhigh' | 'high' | 'medium' | 'low' | 'minimal' | 'none';
  };

  /**
   * A unique identifier representing your end-user, which can
   * help Melara to monitor and detect abuse.
   */
  user?: string;
};

export type MelaraSharedSettings = MelaraProviderOptions & {
  /**
   * @deprecated use `reasoning` instead
   */
  includeReasoning?: boolean;

  /** Names of guardrails saved in your workspace. They add to your
   * key and workspace rules and can never lift them. */
  guardrails?: string[];

  extraBody?: Record<string, unknown>;

  /**
   * Enable usage accounting to get detailed token usage information.
   */
  usage?: {
    /**
     * When true, includes token usage information in the response.
     */
    include: boolean;
  };

  /**
   * Default temperature for model calls. Controls randomness in the output.
   * Can be overridden at call time via generateText/streamText options.
   * Range: 0 to 2, where 0 is deterministic and higher values are more random.
   */
  temperature?: number;

  /**
   * Default top-p (nucleus sampling) for model calls.
   * Can be overridden at call time via generateText/streamText options.
   * Range: 0 to 1.
   */
  topP?: number;

  /**
   * Default top-k sampling for model calls.
   * Can be overridden at call time via generateText/streamText options.
   */
  topK?: number;

  /**
   * Default frequency penalty for model calls.
   * Can be overridden at call time via generateText/streamText options.
   * Range: -2 to 2.
   */
  frequencyPenalty?: number;

  /**
   * Default presence penalty for model calls.
   * Can be overridden at call time via generateText/streamText options.
   * Range: -2 to 2.
   */
  presencePenalty?: number;

  /**
   * Default maximum number of tokens to generate.
   * Can be overridden at call time via generateText/streamText options.
   */
  maxTokens?: number;
};

/**
 * Usage accounting response
 */
export type MelaraUsageAccounting = {
  promptTokens: number;
  promptTokensDetails?: {
    cachedTokens: number;
  };
  completionTokens: number;
  completionTokensDetails?: {
    reasoningTokens: number;
  };
  totalTokens: number;
  cost?: number;
  costDetails?: {
    upstreamInferenceCost: number;
  };
};
