import type {
  Experimental_DecisionModelV4,
  Experimental_DecisionModelV4Answer,
  Experimental_DecisionModelV4CallOptions,
  Experimental_DecisionModelV4Question,
  Experimental_DecisionModelV4Result,
  Experimental_DecisionModelV4State,
  JSONValue,
} from '@ai-sdk/provider';
import type { MelaraProviderPreferences } from '../types/melara-api-types';
import type {
  SerializableMelaraConfig,
  SerializedMelaraModel,
} from '../utils/workflow-serde';

import {
  InvalidArgumentError,
  InvalidResponseDataError,
} from '@ai-sdk/provider';
import {
  combineHeaders,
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
import { withGuardrails } from '../utils/with-guardrails';
import {
  defaultDeserializedConfig,
  serializeMelaraModel,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
} from '../utils/workflow-serde';

export type MelaraDecisionModelId = string;

export type MelaraDecisionSettings = {
  user?: string;
  provider?: MelaraProviderPreferences;
  guardrails?: string[];
  extraBody?: Record<string, unknown>;
};

type MelaraDecisionConfig = {
  provider: string;
  headers: () => Record<string, string | undefined>;
  url: (options: { modelId: string; path: string }) => string;
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  serializableConfig?: SerializableMelaraConfig;
};

const SystemOneResponseSchema = z
  .object({
    model: z.string().nullish(),
    answers: z.record(z.string(), z.record(z.string(), z.unknown())),
    usage: z
      .object({
        input_tokens: z.number().optional(),
        output_tokens: z.number().optional(),
      })
      .passthrough()
      .nullish(),
  })
  .passthrough();

const HTTP_URL_RE = /^https?:\/\/\S+$/i;

function encodeStateForSystemOne(state: Experimental_DecisionModelV4State): {
  state: JSONValue;
  images: Array<string | { content_type: string; base64: string }>;
} {
  const textParts: string[] = [];
  let jsonState: Record<string, JSONValue> | undefined;
  const images: Array<string | { content_type: string; base64: string }> = [];

  for (const part of state) {
    if (part.type === 'text') {
      textParts.push(part.text);
    } else if (part.type === 'json') {
      if (
        typeof part.value === 'object' &&
        part.value !== null &&
        !Array.isArray(part.value)
      ) {
        jsonState = {
          ...(jsonState ?? {}),
          ...(part.value as Record<string, JSONValue>),
        };
      } else {
        textParts.push(JSON.stringify(part.value));
      }
    } else if (part.type === 'file') {
      if (part.data.type === 'url') {
        const urlStr = part.data.originalUrl ?? part.data.url.toString();
        if (!HTTP_URL_RE.test(urlStr)) {
          throw new InvalidArgumentError({
            argument: 'state',
            message: messages.errors.decisionInvalidState,
          });
        }
        images.push(urlStr);
      } else if (part.data.type === 'data') {
        if (!part.mediaType.startsWith('image/')) {
          throw new InvalidArgumentError({
            argument: 'state',
            message: messages.errors.decisionInvalidState,
          });
        }
        if (typeof part.data.data === 'string') {
          let raw = part.data.data;
          if (raw.toLowerCase().startsWith('data:')) {
            const commaIndex = raw.indexOf(',');
            const header = commaIndex >= 0 ? raw.slice(0, commaIndex) : '';
            if (!header.toLowerCase().endsWith(';base64')) {
              throw new InvalidArgumentError({
                argument: 'state',
                message: messages.errors.decisionInvalidState,
              });
            }
            raw = getBase64FromDataUrl(raw);
          }
          if (!raw) {
            throw new InvalidArgumentError({
              argument: 'state',
              message: messages.errors.decisionInvalidState,
            });
          }
          images.push({ content_type: part.mediaType, base64: raw });
        } else {
          images.push({
            content_type: part.mediaType,
            base64: convertUint8ArrayToBase64(part.data.data),
          });
        }
      } else {
        throw new InvalidArgumentError({
          argument: 'state',
          message: messages.errors.decisionInvalidState,
        });
      }
    } else {
      throw new InvalidArgumentError({
        argument: 'state',
        message: messages.errors.decisionInvalidState,
      });
    }
  }

  let encodedState: JSONValue;
  if (jsonState && textParts.length > 0) {
    encodedState = [...textParts, jsonState];
  } else if (jsonState) {
    encodedState = jsonState;
  } else {
    encodedState = textParts.join('\n');
  }

  return { state: encodedState, images };
}

function mapQuestionToSystemOne(
  question: Experimental_DecisionModelV4Question,
): Record<string, unknown> {
  if (question.type === 'boolean') {
    return {
      type: 'noul',
      ...(question.instructions !== undefined && {
        instructions: question.instructions,
      }),
      ...(question.criteria !== undefined && { criteria: question.criteria }),
    };
  }
  return question as Record<string, unknown>;
}

function mapAnswerFromSystemOne(
  answer: Record<string, unknown>,
  rawResponse: unknown,
): Experimental_DecisionModelV4Answer {
  if (answer.type === 'noul' || answer.type === 'boolean') {
    if (typeof answer.noul !== 'number' || !Number.isFinite(answer.noul)) {
      throw new InvalidResponseDataError({
        data: rawResponse,
        message: messages.errors.decisionInvalidResponse,
      });
    }
    return { type: 'boolean', probability: answer.noul };
  }
  if (answer.type === 'choice') {
    if (typeof answer.choice !== 'string') {
      throw new InvalidResponseDataError({
        data: rawResponse,
        message: messages.errors.decisionInvalidResponse,
      });
    }
    return {
      type: 'choice',
      choice: answer.choice,
      ...(answer.probabilities && typeof answer.probabilities === 'object'
        ? { probabilities: answer.probabilities as Record<string, number> }
        : {}),
    };
  }
  if (answer.type === 'score') {
    if (typeof answer.score !== 'number' || !Number.isFinite(answer.score)) {
      throw new InvalidResponseDataError({
        data: rawResponse,
        message: messages.errors.decisionInvalidResponse,
      });
    }
    return {
      type: 'score',
      score: answer.score,
      ...(answer.probabilities && typeof answer.probabilities === 'object'
        ? { probabilities: answer.probabilities as Record<string, number> }
        : {}),
    };
  }
  if (answer.type === 'box') {
    const box = answer.box as Record<string, unknown> | undefined;
    if (
      !box ||
      typeof box.top !== 'number' ||
      !Number.isFinite(box.top) ||
      typeof box.bottom !== 'number' ||
      !Number.isFinite(box.bottom) ||
      typeof box.left !== 'number' ||
      !Number.isFinite(box.left) ||
      typeof box.right !== 'number' ||
      !Number.isFinite(box.right)
    ) {
      throw new InvalidResponseDataError({
        data: rawResponse,
        message: messages.errors.decisionInvalidResponse,
      });
    }
    return {
      type: 'box',
      box: {
        top: box.top,
        bottom: box.bottom,
        left: box.left,
        right: box.right,
      },
    };
  }
  if (answer.type === 'refusal') {
    return { type: 'refusal' };
  }
  throw new InvalidResponseDataError({
    data: rawResponse,
    message: messages.errors.decisionInvalidResponse,
  });
}

export class MelaraDecisionModel implements Experimental_DecisionModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider = 'melara';
  readonly supportedQuestionTypes = [
    'boolean',
    'choice',
    'score',
    'box',
  ] as const;
  readonly modelId: MelaraDecisionModelId;
  readonly settings: MelaraDecisionSettings;
  private readonly config: MelaraDecisionConfig;

  constructor(
    modelId: MelaraDecisionModelId,
    settings: MelaraDecisionSettings,
    config: MelaraDecisionConfig,
  ) {
    this.modelId = modelId;
    this.settings = settings;
    this.config = config;
  }

  static [WORKFLOW_SERIALIZE](
    model: MelaraDecisionModel,
  ): SerializedMelaraModel<MelaraDecisionSettings> {
    return serializeMelaraModel({
      modelId: model.modelId,
      settings: model.settings,
      serializableConfig: model.config.serializableConfig,
    });
  }

  static [WORKFLOW_DESERIALIZE](
    data: SerializedMelaraModel<MelaraDecisionSettings>,
  ): MelaraDecisionModel {
    return new MelaraDecisionModel(
      data.modelId,
      data.settings,
      defaultDeserializedConfig('melara.decision', data.config),
    );
  }

  async doDecide(
    options: Experimental_DecisionModelV4CallOptions,
  ): Promise<Experimental_DecisionModelV4Result> {
    const { state, images } = encodeStateForSystemOne(options.state);
    const questions: Record<string, unknown> = {};
    for (const [id, question] of Object.entries(options.questions)) {
      questions[id] = mapQuestionToSystemOne(question);
    }

    const melaraOptions = (options.providerOptions?.melara ?? {}) as Record<
      string,
      unknown
    >;
    const body: Record<string, unknown> = {
      model: this.modelId,
      state,
      questions,
      ...(images.length > 0 && { images }),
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
        url: this.config.url({ path: '/systemone', modelId: this.modelId }),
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
          SystemOneResponseSchema,
        ),
        abortSignal: options.abortSignal,
        fetch: this.config.fetch,
      }),
    );

    const answers: Record<string, Experimental_DecisionModelV4Answer> = {};
    for (const [id, answer] of Object.entries(value.answers)) {
      answers[id] = mapAnswerFromSystemOne(answer, rawValue);
    }

    return {
      answers,
      ...(value.usage && {
        usage: {
          inputTokens: value.usage.input_tokens,
          outputTokens: value.usage.output_tokens,
        },
      }),
      warnings: [],
      response: {
        modelId: value.model ?? this.modelId,
        timestamp: new Date(),
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }
}
