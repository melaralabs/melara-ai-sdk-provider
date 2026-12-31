import type {
  Experimental_DecisionModelV4State,
  Experimental_ExtractionModelV4,
  Experimental_ExtractionModelV4Answer,
  Experimental_ExtractionModelV4CallOptions,
  Experimental_ExtractionModelV4Result,
  SharedV4Warning,
} from '@ai-sdk/provider';
import type { MelaraProviderPreferences } from '../types/melara-api-types';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import { InvalidArgumentError } from '@ai-sdk/provider';
import {
  combineHeaders,
  convertBase64ToUint8Array,
  convertUint8ArrayToBase64,
  createJsonResponseHandler,
  postJsonToApi,
} from '@ai-sdk/provider-utils';
import { z } from 'zod/v4';
import { getBase64FromDataUrl } from '../chat/file-url-utils';
import messages from '../locales/en.json';
import { melaraFailedResponseHandler } from '../schemas/error-response';
import { applyMergedProviderRouting } from '../utils/merge-provider-routing';
import { withRetryRule } from '../utils/retry-rule';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';

export type MelaraExtractionModelId = string;

export type MelaraExtractionSettings = {
  user?: string;
  provider?: MelaraProviderPreferences;
  guardrails?: string[];
  extraBody?: Record<string, unknown>;
};

type MelaraExtractionConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

const MAX_ASSETS = 8;
const MAX_ASSET_BYTES = 4 * 1024 * 1024;
const MAX_TOTAL_ASSET_BYTES = 8 * 1024 * 1024;
const ALLOWED_FORMATS = new Set(['png', 'jpg', 'jpeg', 'webp', 'pdf']);
const BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/;

const ExtractionResponseSchema = z
  .object({
    id: z.string().nullish(),
    model: z.string(),
    answers: z.record(z.string(), z.record(z.string(), z.unknown())),
    usage: z
      .object({
        input_tokens: z.number().optional(),
        output_tokens: z.number().optional(),
        cost: z.number().nullish(),
        state_tokens: z.number().nullish(),
        image_tokens: z.number().nullish(),
        schema_tokens: z.number().nullish(),
        passes: z.number().nullish(),
      })
      .passthrough()
      .nullish(),
  })
  .passthrough();

function assetFormat(mediaType: string): string {
  const mime = mediaType.split(';', 1)[0]?.trim().toLowerCase() ?? '';
  return mime.includes('/') ? mime.slice(mime.indexOf('/') + 1) : mime;
}

function decodeStrictBase64(raw: string): Uint8Array {
  if (
    !raw ||
    raw.toLowerCase().startsWith('data:') ||
    /\s/.test(raw) ||
    raw.length % 4 !== 0 ||
    !BASE64_RE.test(raw)
  ) {
    throw new InvalidArgumentError({
      argument: 'state',
      message: messages.errors.extractionInvalidAsset,
    });
  }
  let bytes: Uint8Array;
  try {
    bytes = convertBase64ToUint8Array(raw);
  } catch {
    throw new InvalidArgumentError({
      argument: 'state',
      message: messages.errors.extractionInvalidAsset,
    });
  }
  if (bytes.length === 0 || convertUint8ArrayToBase64(bytes) !== raw) {
    throw new InvalidArgumentError({
      argument: 'state',
      message: messages.errors.extractionInvalidAsset,
    });
  }
  return bytes;
}

function encodeExtractionState(state: Experimental_DecisionModelV4State): {
  stateText: string;
  assets: Record<string, { format: string; data_base64: string }>;
} {
  const textParts: string[] = [];
  const assets: Record<string, { format: string; data_base64: string }> = {};
  let totalBytes = 0;
  let assetIndex = 0;

  for (const part of state) {
    if (part.type === 'text') {
      textParts.push(part.text);
    } else if (part.type === 'json') {
      textParts.push(JSON.stringify(part.value));
    } else if (part.type === 'file') {
      if (assetIndex >= MAX_ASSETS) {
        throw new InvalidArgumentError({
          argument: 'state',
          message: messages.errors.extractionInvalidAsset,
        });
      }
      if (part.data.type !== 'data') {
        throw new InvalidArgumentError({
          argument: 'state',
          message: messages.errors.extractionInvalidAsset,
        });
      }
      const format = assetFormat(part.mediaType);
      if (!ALLOWED_FORMATS.has(format)) {
        throw new InvalidArgumentError({
          argument: 'state',
          message: messages.errors.extractionInvalidAsset,
        });
      }
      let raw: string;
      if (typeof part.data.data === 'string') {
        if (part.data.data.toLowerCase().startsWith('data:')) {
          const commaIndex = part.data.data.indexOf(',');
          const header =
            commaIndex >= 0 ? part.data.data.slice(0, commaIndex) : '';
          if (!header.toLowerCase().endsWith(';base64')) {
            throw new InvalidArgumentError({
              argument: 'state',
              message: messages.errors.extractionInvalidAsset,
            });
          }
          raw = getBase64FromDataUrl(part.data.data);
        } else {
          raw = part.data.data;
        }
      } else {
        raw = convertUint8ArrayToBase64(part.data.data);
      }
      const decoded = decodeStrictBase64(raw);
      totalBytes += decoded.length;
      if (
        decoded.length > MAX_ASSET_BYTES ||
        totalBytes > MAX_TOTAL_ASSET_BYTES
      ) {
        throw new InvalidArgumentError({
          argument: 'state',
          message: messages.errors.extractionInvalidAsset,
        });
      }
      const key = `asset_${assetIndex++}`;
      assets[key] = { format, data_base64: raw };
    }
  }

  return { stateText: textParts.join('\n'), assets };
}

function mapExtractionAnswer(
  raw: Record<string, unknown>,
): Experimental_ExtractionModelV4Answer {
  const { p_null, ...rest } = raw;
  return {
    ...rest,
    ...(p_null !== undefined && { pNull: p_null }),
  } as unknown as Experimental_ExtractionModelV4Answer;
}

function hasGuardrails(value: unknown): boolean {
  return Array.isArray(value)
    ? value.length > 0
    : value !== undefined && value !== null;
}

export class MelaraExtractionModel implements Experimental_ExtractionModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly supportedFieldTypes = [
    'text',
    'number',
    'date',
    'time',
    'datetime',
    'duration',
    'list',
  ] as const;
  readonly modelId: MelaraExtractionModelId;
  readonly settings: MelaraExtractionSettings;
  private readonly config: MelaraExtractionConfig;

  constructor(
    modelId: MelaraExtractionModelId,
    settings: MelaraExtractionSettings,
    config: MelaraExtractionConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraExtractionModel,
  ): SerializedMelaraModel<MelaraExtractionSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraExtractionSettings>,
  ): MelaraExtractionModel {
    return new MelaraExtractionModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.extraction', data.config),
    );
  }

  async doExtract(
    options: Experimental_ExtractionModelV4CallOptions,
  ): Promise<Experimental_ExtractionModelV4Result> {
    const warnings: SharedV4Warning[] = [];
    const { stateText: rawStateText, assets } = encodeExtractionState(
      options.state,
    );
    const assetKeys = Object.keys(assets);
    const hasAssets = assetKeys.length > 0;
    if (!rawStateText && !hasAssets) {
      throw new InvalidArgumentError({
        argument: 'state',
        message: messages.errors.extractionInvalidState,
      });
    }

    let stateText = rawStateText;
    if (stateText && hasAssets) {
      const singleKeyState =
        assetKeys.length === 1 && stateText === assetKeys[0];
      if (!singleKeyState) {
        const instructions = Object.values(options.fields)
          .map((spec) =>
            typeof spec.instructions === 'string' ? spec.instructions : '',
          )
          .filter(Boolean);
        const missingKeys = assetKeys.filter(
          (key) =>
            !stateText.includes(key) &&
            !instructions.some((text) => text.includes(key)),
        );
        if (missingKeys.length > 0) {
          stateText = `${stateText}\n${missingKeys.join(' ')}`;
        }
      }
    }

    const melaraOptions = (options.providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const body: Record<string, unknown> = {
      model: this.modelId,
      fields: options.fields,
      ...(stateText && { state: stateText }),
      ...(hasAssets && { assets }),
      ...(options.referenceDate !== undefined && {
        reference_date: options.referenceDate,
      }),
      ...(this.settings.user !== undefined && { user: this.settings.user }),
      ...(this.settings.provider !== undefined && {
        provider: this.settings.provider,
      }),
      ...this.config.extraBody,
      ...this.settings.extraBody,
      ...melaraOptions,
    };
    if (
      hasGuardrails(this.config.extraBody?.guardrails) ||
      hasGuardrails(this.settings.guardrails) ||
      hasGuardrails(this.settings.extraBody?.guardrails) ||
      hasGuardrails(melaraOptions.guardrails) ||
      hasGuardrails(body.guardrails)
    ) {
      throw new InvalidArgumentError({
        argument: 'guardrails',
        message: messages.errors.extractionGuardrailsUnsupported,
      });
    }
    delete body.guardrails;
    applyMergedProviderRouting(
      body,
      this.settings.provider,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      melaraOptions.provider,
    );

    const { value, responseHeaders, rawValue } = await withRetryRule(() =>
      postJsonToApi({
        url: this.config.url({ path: '/extractions', modelId: this.modelId }),
        headers: combineHeaders(this.config.headers(), options.headers),
        body,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          ExtractionResponseSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    const answers: Record<string, Experimental_ExtractionModelV4Answer> = {};
    for (const [id, raw] of Object.entries(value.answers)) {
      answers[id] = mapExtractionAnswer(raw);
    }

    const usageMeta = value.usage
      ? {
          ...(value.usage.cost != null && { cost: value.usage.cost }),
          ...(value.usage.state_tokens != null && {
            stateTokens: value.usage.state_tokens,
          }),
          ...(value.usage.image_tokens != null && {
            imageTokens: value.usage.image_tokens,
          }),
          ...(value.usage.schema_tokens != null && {
            schemaTokens: value.usage.schema_tokens,
          }),
          ...(value.usage.passes != null && { passes: value.usage.passes }),
        }
      : undefined;

    return {
      answers,
      ...(value.usage && {
        usage: {
          inputTokens:
            value.usage.input_tokens ??
            (value.usage.state_tokens ?? 0) +
              (value.usage.image_tokens ?? 0) +
              (value.usage.schema_tokens ?? 0),
          outputTokens: value.usage.output_tokens ?? 0,
        },
      }),
      ...(usageMeta &&
        Object.keys(usageMeta).length > 0 && {
          providerMetadata: { melara: { usage: usageMeta } },
        }),
      warnings,
      response: {
        id: value.id ?? undefined,
        modelId: value.model,
        timestamp: new Date(),
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }
}
