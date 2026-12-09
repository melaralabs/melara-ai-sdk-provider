import type {
  SharedV4Warning,
  SpeechModelV4,
  SpeechModelV4CallOptions,
} from '@ai-sdk/provider';
import type {
  MelaraSpeechModelId,
  MelaraSpeechSettings,
} from '../types/melara-audio-settings';

import {
  combineHeaders,
  createBinaryResponseHandler,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import messages from '../locales/en.json';
import { melaraFailedResponseHandler } from '../schemas/error-response';
import { withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';

type MelaraSpeechConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
};

type SpeechResult = Awaited<ReturnType<SpeechModelV4['doGenerate']>>;

export class MelaraSpeechModel implements SpeechModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraSpeechModelId;
  readonly settings: MelaraSpeechSettings;

  private readonly config: MelaraSpeechConfig;

  constructor(
    modelId: MelaraSpeechModelId,
    settings: MelaraSpeechSettings,
    config: MelaraSpeechConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  async doGenerate(options: SpeechModelV4CallOptions): Promise<SpeechResult> {
    const {
      text,
      voice,
      outputFormat,
      instructions,
      speed,
      language,
      abortSignal,
      headers,
      providerOptions,
    } = options;

    const warnings: SharedV4Warning[] = [];

    if (language !== undefined) {
      warnings.push({
        type: 'unsupported',
        feature: 'language',
        details: messages.warnings.speechLanguage,
      });
    }

    const fields: Record<string, unknown> = {
      model: this.modelId,
      input: text,
      ...(voice !== undefined && { voice }),
      ...(outputFormat !== undefined && { response_format: outputFormat }),
      ...(instructions !== undefined && { instructions }),
      ...(speed !== undefined && { speed }),
      ...(this.settings.user !== undefined && { user: this.settings.user }),
      ...this.config.extraBody,
      ...this.settings.extraBody,
      ...providerOptions?.melara,
    };
    const body = withGuardrails(
      fields,
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      providerOptions?.melara?.guardrails,
    );

    const { value: audio, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({
          path: '/audio/speech',
          modelId: this.modelId,
        }),
        headers: combineHeaders(this.config.headers(), headers),
        body,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createBinaryResponseHandler(),
        abortSignal,
        fetch: this.config.fetch,
      }),
    );

    return {
      audio,
      warnings,
      request: { body: JSON.stringify(body) },
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: responseHeaders,
      },
    };
  }
}
