import type {
  JSONObject,
  TranscriptionModelV4,
  TranscriptionModelV4CallOptions,
} from '@ai-sdk/provider';
import type {
  MelaraTranscriptionModelId,
  MelaraTranscriptionSettings,
} from '../types/melara-audio-settings';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import {
  combineHeaders,
  convertBase64ToUint8Array,
  createJsonResponseHandler,
  postFormDataToApi,
} from '@ai-sdk/provider-utils';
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
import { MelaraTranscriptionResponseSchema } from './schemas';

type MelaraTranscriptionConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

type TranscriptionResult = Awaited<
  ReturnType<TranscriptionModelV4['doGenerate']>
>;

export class MelaraTranscriptionModel implements TranscriptionModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly modelId: MelaraTranscriptionModelId;
  readonly settings: MelaraTranscriptionSettings;

  private readonly config: MelaraTranscriptionConfig;

  constructor(
    modelId: MelaraTranscriptionModelId,
    settings: MelaraTranscriptionSettings,
    config: MelaraTranscriptionConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraTranscriptionModel,
  ): SerializedMelaraModel<MelaraTranscriptionSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraTranscriptionSettings>,
  ): MelaraTranscriptionModel {
    return new MelaraTranscriptionModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.transcription', data.config),
    );
  }

  async doGenerate(
    options: TranscriptionModelV4CallOptions,
  ): Promise<TranscriptionResult> {
    const {
      audio,
      mediaType,
      timestampGranularities,
      abortSignal,
      headers,
      providerOptions,
    } = options;

    const melaraOptions = (providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const fields = withGuardrails<Record<string, unknown>>(
      {
        ...(this.settings.user !== undefined && { user: this.settings.user }),
        ...(timestampGranularities?.length && {
          timestamp_granularities: timestampGranularities,
        }),
        ...this.config.extraBody,
        ...this.settings.extraBody,
        ...melaraOptions,
      },
      this.config.extraBody?.guardrails,
      this.settings.guardrails,
      this.settings.extraBody?.guardrails,
      melaraOptions.guardrails,
    );
    applyMergedProviderRouting(
      fields,
      this.config.extraBody?.provider,
      this.settings.extraBody?.provider,
      melaraOptions.provider,
    );
    // Timestamps and speaker labels only come back in `verbose_json`, and some
    // models reject it, so it is asked for only when needed.
    if (fields.timestamp_granularities || fields.diarize === true) {
      fields.response_format ??= 'verbose_json';
    }

    const formData = new FormData();
    formData.append('model', this.modelId);
    formData.append(
      'file',
      new Blob(
        [
          new Uint8Array(
            typeof audio === 'string'
              ? convertBase64ToUint8Array(audio)
              : audio,
          ),
        ],
        { type: mediaType },
      ),
      `audio.${audioExtension(mediaType)}`,
    );
    appendFields(formData, fields);

    const {
      value: response,
      responseHeaders,
      rawValue,
    } = await withRetryRule(() =>
      postFormDataToApi({
        url: this.config.url({
          path: '/audio/transcriptions',
          modelId: this.modelId,
        }),
        headers: withoutContentType(
          combineHeaders(this.config.headers(), headers),
        ),
        formData,
        failedResponseHandler: melaraFailedResponseHandler,
        successfulResponseHandler: createJsonResponseHandler(
          MelaraTranscriptionResponseSchema,
        ),
        abortSignal,
        fetch: this.config.fetch,
      }),
    );

    const cost = response.usage?.cost;
    // Newer releases of `ai` read `words`; the raw ones keep speaker labels.
    const words = response.words ?? undefined;
    const metadata = {
      ...(cost != null && { cost }),
      ...(words && { words: words as JSONObject[] }),
    };
    return {
      ...(words && {
        words: words.map((word) => ({
          text: word.word,
          startSecond: word.start,
          endSecond: word.end,
        })),
      }),
      text: response.text,
      segments: (response.segments ?? []).map((segment) => ({
        text: segment.text,
        startSecond: segment.start,
        endSecond: segment.end,
      })),
      language: response.language ?? undefined,
      durationInSeconds:
        response.duration ?? response.usage?.seconds ?? undefined,
      warnings: [],
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: responseHeaders,
        body: rawValue,
      },
      ...(Object.keys(metadata).length > 0 && {
        providerMetadata: { melara: metadata },
      }),
    };
  }
}

function withoutContentType(headers: Record<string, string | undefined>) {
  return Object.fromEntries(
    Object.entries(headers).filter(
      ([name]) => name.toLowerCase() !== 'content-type',
    ),
  );
}

const LIST_FIELDS = new Set([
  'guardrails',
  'keyterms',
  'timestamp_granularities',
]);

const RESERVED_FORM_FIELDS = new Set(['model', 'file']);

function appendFields(formData: FormData, fields: Record<string, unknown>) {
  for (const [key, value] of Object.entries(fields)) {
    if (
      value === undefined ||
      value === null ||
      RESERVED_FORM_FIELDS.has(key.toLowerCase())
    ) {
      continue;
    }
    const name = LIST_FIELDS.has(key) ? `${key}[]` : key;
    for (const item of Array.isArray(value) ? value : [value]) {
      formData.append(
        name,
        typeof item === 'object' ? JSON.stringify(item) : String(item),
      );
    }
  }
}

const SUBTYPE_TO_EXTENSION: Record<string, string> = {
  mpeg: 'mp3',
  mpga: 'mp3',
  wave: 'wav',
  'vnd.wave': 'wav',
  mp4: 'm4a',
  vorbis: 'ogg',
};

function audioExtension(mediaType: string): string {
  const mime = mediaType.split(';', 1)[0]!.trim().toLowerCase();
  if (!mime) {
    return 'bin';
  }
  const slashIndex = mime.indexOf('/');
  const major = slashIndex >= 0 ? mime.slice(0, slashIndex) : '';
  const rawSubtype = (slashIndex >= 0 ? mime.slice(slashIndex + 1) : mime)
    .replace(/^x-/, '')
    .replace(/[^a-z0-9.+-]/g, '');
  if (!rawSubtype) {
    return 'bin';
  }
  if (major === 'video' && rawSubtype === 'mp4') {
    return 'mp4';
  }
  return SUBTYPE_TO_EXTENSION[rawSubtype] ?? rawSubtype;
}
