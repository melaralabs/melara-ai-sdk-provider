import type {
  SharedV4Warning,
  SpeechModelV4,
  SpeechModelV4CallOptions,
} from '@ai-sdk/provider';
import type { ResponseHandler } from '@ai-sdk/provider-utils';
import type {
  MelaraSpeechModelId,
  MelaraSpeechSettings,
} from '../types/melara-audio-settings';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import { APICallError, InvalidResponseDataError } from '@ai-sdk/provider';
import {
  combineHeaders,
  createBinaryResponseHandler,
  getFromApi,
  isAbortError,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import { z } from 'zod/v4';
import messages from '../locales/en.json';
import { melaraFailedResponseHandler } from '../schemas/error-response';
import { applyMergedProviderRouting } from '../utils/merge-provider-routing';
import { neverRetry, withRetryRule } from '../utils/retry-rule';
import { withGuardrails } from '../utils/with-guardrails';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';

const MelaraSpeechUrlSchema = z
  .object({
    url: z.string(),
    expires_at: z.number(),
    media_type: z.string(),
  })
  .passthrough();

type SpeechPayload =
  | { kind: 'binary'; audio: Uint8Array }
  | { kind: 'json'; rawText: string };

const speechResponseHandler: ResponseHandler<SpeechPayload> = async ({
  response,
}) => {
  const responseHeaders = Object.fromEntries(response.headers.entries());
  const contentType = response.headers.get('content-type')?.toLowerCase() ?? '';
  if (contentType.includes('application/json')) {
    return {
      value: { kind: 'json', rawText: await response.text() },
      responseHeaders,
    };
  }
  const buffer = new Uint8Array(await response.arrayBuffer());
  return {
    value: { kind: 'binary', audio: buffer },
    responseHeaders,
  };
};

type MelaraSpeechConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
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

  static [WORKFLOW_SERIALIZE](
    model: MelaraSpeechModel,
  ): SerializedMelaraModel<MelaraSpeechSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraSpeechSettings>,
  ): MelaraSpeechModel {
    return new MelaraSpeechModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.speech', data.config),
    );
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

    const melaraOptions = (providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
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
      ...melaraOptions,
    };
    applyMergedProviderRouting(
      fields,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      melaraOptions.provider,
    );
    const body = withGuardrails(
      fields,
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      providerOptions?.melara?.guardrails,
    );

    const { value: payload, responseHeaders } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({
          path: '/audio/speech',
          modelId: this.modelId,
        }),
        headers: combineHeaders(this.config.headers(), headers),
        body,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: speechResponseHandler,
        abortSignal,
        fetch: this.config.fetch,
      }),
    );

    if (payload.kind === 'json') {
      let rawValue: unknown;
      try {
        rawValue = JSON.parse(payload.rawText);
      } catch {
        throw new InvalidResponseDataError({
          data: payload.rawText,
          message: messages.errors.speechInvalidUrlResponse,
        });
      }
      const parsed = MelaraSpeechUrlSchema.safeParse(rawValue);
      if (!parsed.success) {
        throw new InvalidResponseDataError({
          data: rawValue,
          message: messages.errors.speechInvalidUrlResponse,
        });
      }
      const urlPayload = parsed.data;
      let downloaded: Uint8Array;
      try {
        const res = await neverRetry(() =>
          getFromApi({
            url: urlPayload.url,
            validateUrl: true,
            successfulResponseHandler: createBinaryResponseHandler(),
            failedResponseHandler: melaraFailedResponseHandler,
            abortSignal,
            fetch: this.config.fetch,
          }),
        );
        downloaded = res.value;
      } catch (err) {
        if (isAbortError(err)) {
          throw err;
        }
        throw new APICallError({
          message: messages.errors.speechDownloadFailed,
          url: urlPayload.url,
          requestBodyValues: {},
          cause: err,
          isRetryable: false,
        });
      }
      if (downloaded.length === 0) {
        throw new APICallError({
          message: messages.errors.speechDownloadFailed,
          url: urlPayload.url,
          requestBodyValues: {},
          isRetryable: false,
        });
      }
      return {
        audio: downloaded,
        warnings,
        request: { body: JSON.stringify(body) },
        response: {
          timestamp: new Date(),
          modelId: this.modelId,
          headers: responseHeaders,
        },
        providerMetadata: {
          melara: {
            url: urlPayload.url,
            expiresAt: urlPayload.expires_at,
            mediaType: urlPayload.media_type,
          },
        },
      };
    }

    return {
      audio: payload.audio,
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
