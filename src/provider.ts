import type { ProviderV4 } from '@ai-sdk/provider';
import type { MelaraDecisionModelId, MelaraDecisionSettings } from './decision';
import type {
  MelaraExtractionModelId,
  MelaraExtractionSettings,
} from './extraction';
import type { MelaraRealtimeFactory } from './realtime/melara-realtime-factory';
import type {
  MelaraRerankingModelId,
  MelaraRerankingSettings,
} from './reranking';
import type {
  MelaraSpeechModelId,
  MelaraSpeechSettings,
  MelaraTranscriptionModelId,
  MelaraTranscriptionSettings,
} from './types/melara-audio-settings';
import type {
  MelaraChatModelId,
  MelaraChatSettings,
} from './types/melara-chat-settings';
import type {
  MelaraEmbeddingModelId,
  MelaraEmbeddingSettings,
} from './types/melara-embedding-settings';
import type {
  MelaraImageModelId,
  MelaraImageSettings,
} from './types/melara-image-settings';
import type {
  MelaraResponsesModelId,
  MelaraResponsesSettings,
} from './types/melara-responses-settings';
import type { SerializableMelaraConfig } from './utils/workflow-serde';
import type { MelaraVideoModelId, MelaraVideoSettings } from './video';

import {
  loadApiKey,
  loadOptionalSetting,
  withoutTrailingSlash,
} from '@ai-sdk/provider-utils';
import { MelaraChatLanguageModel } from './chat';
import { MelaraDecisionModel } from './decision';
import { DEFAULT_BASE_URL } from './defaults';
import { MelaraEmbeddingModel } from './embedding';
import { MelaraExtractionModel } from './extraction';
import { MelaraImageModel } from './image';
import { createMelaraRealtimeFactory } from './realtime/melara-realtime-factory';
import { MelaraRerankingModel } from './reranking';
import { MelaraResponsesLanguageModel } from './responses';
import { MelaraSpeechModel } from './speech';
import { MelaraTranscriptionModel } from './transcription';
import { removeUndefinedEntries } from './utils/remove-undefined';
import { withUserAgentSuffix } from './utils/with-user-agent-suffix';
import { sanitizeSerializableHeaders } from './utils/workflow-serde';
import { VERSION } from './version';
import { MelaraVideoModel } from './video';

export type {
  MelaraChatModelId,
  MelaraChatSettings,
  MelaraDecisionModelId,
  MelaraDecisionSettings,
  MelaraEmbeddingModelId,
  MelaraEmbeddingSettings,
  MelaraExtractionModelId,
  MelaraExtractionSettings,
  MelaraImageModelId,
  MelaraImageSettings,
  MelaraRealtimeFactory,
  MelaraRerankingModelId,
  MelaraRerankingSettings,
  MelaraResponsesModelId,
  MelaraResponsesSettings,
  MelaraSpeechModelId,
  MelaraSpeechSettings,
  MelaraTranscriptionModelId,
  MelaraTranscriptionSettings,
  MelaraVideoModelId,
  MelaraVideoSettings,
};

export interface MelaraProvider
  extends Pick<
    ProviderV4,
    'specificationVersion' | 'languageModel' | 'embeddingModel' | 'imageModel'
  > {
  speechModel(
    modelId: MelaraSpeechModelId,
    settings?: MelaraSpeechSettings,
  ): MelaraSpeechModel;
  transcriptionModel(
    modelId: MelaraTranscriptionModelId,
    settings?: MelaraTranscriptionSettings,
  ): MelaraTranscriptionModel;
  (
    modelId: MelaraChatModelId,
    settings?: MelaraChatSettings,
  ): MelaraChatLanguageModel;
  languageModel(
    modelId: MelaraChatModelId,
    settings?: MelaraChatSettings,
  ): MelaraChatLanguageModel;
  chat(
    modelId: MelaraChatModelId,
    settings?: MelaraChatSettings,
  ): MelaraChatLanguageModel;
  responses(
    modelId: MelaraResponsesModelId,
    settings?: MelaraResponsesSettings,
  ): MelaraResponsesLanguageModel;
  textEmbeddingModel(
    modelId: MelaraEmbeddingModelId,
    settings?: MelaraEmbeddingSettings,
  ): MelaraEmbeddingModel;
  embeddingModel(
    modelId: MelaraEmbeddingModelId,
    settings?: MelaraEmbeddingSettings,
  ): MelaraEmbeddingModel;
  imageModel(
    modelId: MelaraImageModelId,
    settings?: MelaraImageSettings,
  ): MelaraImageModel;
  rerankingModel(
    modelId: MelaraRerankingModelId,
    settings?: MelaraRerankingSettings,
  ): MelaraRerankingModel;
  videoModel(
    modelId: MelaraVideoModelId,
    settings?: MelaraVideoSettings,
  ): MelaraVideoModel;
  decisionModel(
    modelId: MelaraDecisionModelId,
    settings?: MelaraDecisionSettings,
  ): MelaraDecisionModel;
  extractionModel(
    modelId: MelaraExtractionModelId,
    settings?: MelaraExtractionSettings,
  ): MelaraExtractionModel;
  /**
   * Experimental Realtime voice and text sessions over the gateway's
   * /v1/realtime. `getToken` runs on a trusted server and returns a
   * short-lived client secret for the browser session.
   */
  experimental_realtime: MelaraRealtimeFactory;
}

export interface MelaraProviderSettings {
  baseURL?: string;
  apiKey?: string;
  headers?: Record<string, string | undefined>;
  compatibility?: 'strict' | 'compatible';
  fetch?: typeof fetch;
  extraBody?: Record<string, unknown>;
  appName?: string;
  appUrl?: string;
}

export function createMelara(
  options: MelaraProviderSettings = {},
): MelaraProvider {
  const baseURL = withoutTrailingSlash(
    loadOptionalSetting({
      settingValue: options.baseURL,
      environmentVariableName: 'MELARA_BASE_URL',
    }) ?? DEFAULT_BASE_URL,
  ) as string;
  const compatibility = options.compatibility ?? 'strict';

  const getHeaders = () => {
    const cleanedOptionsHeaders = options.headers
      ? removeUndefinedEntries(options.headers)
      : undefined;
    const headers = new Headers({
      Authorization: `Bearer ${loadApiKey({
        apiKey: options.apiKey,
        environmentVariableName: 'MELARA_API_KEY',
        description: 'Melara',
      })}`,
      ...(options.appName && { 'X-Melara-App-Name': options.appName }),
      ...(options.appUrl && { 'X-Melara-App-Url': options.appUrl }),
      ...cleanedOptionsHeaders,
    });
    const appName = headers.get('X-Title');
    const appUrl = headers.get('HTTP-Referer');
    if (!headers.has('X-Melara-App-Name') && appName !== null) {
      headers.set('X-Melara-App-Name', appName);
    }
    if (!headers.has('X-Melara-App-Url') && appUrl !== null) {
      headers.set('X-Melara-App-Url', appUrl);
    }
    headers.delete('X-Title');
    headers.delete('HTTP-Referer');
    return withUserAgentSuffix(
      Object.fromEntries(headers),
      `ai-sdk/melara/${VERSION}`,
    );
  };

  const cleanedStaticHeaders = sanitizeSerializableHeaders(options.headers);
  const serializableConfig: SerializableMelaraConfig = {
    baseURL,
    ...(options.extraBody && { extraBody: options.extraBody }),
    ...(options.appName && { appName: options.appName }),
    ...(options.appUrl && { appUrl: options.appUrl }),
    ...(cleanedStaticHeaders && { headers: cleanedStaticHeaders }),
  };

  const createChatModel = (
    modelId: MelaraChatModelId,
    settings: MelaraChatSettings = {},
  ) =>
    new MelaraChatLanguageModel(modelId, settings, {
      provider: 'melara.chat',
      url: ({ path }) => `${baseURL}${path}`,
      headers: getHeaders,
      compatibility,
      fetch: options.fetch,
      extraBody: options.extraBody,
      serializableConfig: { ...serializableConfig, compatibility },
    });

  const createResponsesModel = (
    modelId: MelaraResponsesModelId,
    settings: MelaraResponsesSettings = {},
  ) =>
    new MelaraResponsesLanguageModel(modelId, settings, {
      provider: 'melara.responses',
      url: ({ path }) => `${baseURL}${path}`,
      headers: getHeaders,
      fetch: options.fetch,
      extraBody: options.extraBody,
      serializableConfig,
    });

  const createEmbeddingModel = (
    modelId: MelaraEmbeddingModelId,
    settings: MelaraEmbeddingSettings = {},
  ) =>
    new MelaraEmbeddingModel(modelId, settings, {
      provider: 'melara.embedding',
      url: ({ path }) => `${baseURL}${path}`,
      headers: getHeaders,
      fetch: options.fetch,
      extraBody: options.extraBody,
      serializableConfig,
    });

  const createImageModel = (
    modelId: MelaraImageModelId,
    settings: MelaraImageSettings = {},
  ) =>
    new MelaraImageModel(modelId, settings, {
      provider: 'melara.image',
      url: ({ path }) => `${baseURL}${path}`,
      headers: getHeaders,
      fetch: options.fetch,
      extraBody: options.extraBody,
      serializableConfig,
    });

  const audioConfig = {
    url: ({ path }: { path: string }) => `${baseURL}${path}`,
    headers: getHeaders,
    fetch: options.fetch,
    extraBody: options.extraBody,
    serializableConfig,
  };

  const createSpeechModel = (
    modelId: MelaraSpeechModelId,
    settings: MelaraSpeechSettings = {},
  ) =>
    new MelaraSpeechModel(modelId, settings, {
      provider: 'melara.speech',
      ...audioConfig,
    });

  const createTranscriptionModel = (
    modelId: MelaraTranscriptionModelId,
    settings: MelaraTranscriptionSettings = {},
  ) =>
    new MelaraTranscriptionModel(modelId, settings, {
      provider: 'melara.transcription',
      ...audioConfig,
    });

  const createRerankingModel = (
    modelId: MelaraRerankingModelId,
    settings: MelaraRerankingSettings = {},
  ) =>
    new MelaraRerankingModel(modelId, settings, {
      provider: 'melara.reranking',
      ...audioConfig,
    });

  const createVideoModel = (
    modelId: MelaraVideoModelId,
    settings: MelaraVideoSettings = {},
  ) =>
    new MelaraVideoModel(modelId, settings, {
      provider: 'melara.video',
      ...audioConfig,
    });

  const createDecisionModel = (
    modelId: MelaraDecisionModelId,
    settings: MelaraDecisionSettings = {},
  ) =>
    new MelaraDecisionModel(modelId, settings, {
      provider: 'melara.decision',
      ...audioConfig,
    });

  const createExtractionModel = (
    modelId: MelaraExtractionModelId,
    settings: MelaraExtractionSettings = {},
  ) =>
    new MelaraExtractionModel(modelId, settings, {
      provider: 'melara.extraction',
      ...audioConfig,
    });

  const provider = (
    modelId: MelaraChatModelId,
    settings?: MelaraChatSettings,
  ) => createChatModel(modelId, settings);
  provider.specificationVersion = 'v4' as const;
  provider.languageModel = createChatModel;
  provider.chat = createChatModel;
  provider.responses = createResponsesModel;
  provider.textEmbeddingModel = createEmbeddingModel;
  provider.embeddingModel = createEmbeddingModel;
  provider.imageModel = createImageModel;
  provider.speechModel = createSpeechModel;
  provider.transcriptionModel = createTranscriptionModel;
  provider.rerankingModel = createRerankingModel;
  provider.videoModel = createVideoModel;
  provider.decisionModel = createDecisionModel;
  provider.extractionModel = createExtractionModel;
  provider.experimental_realtime = createMelaraRealtimeFactory({
    provider: 'melara.realtime',
    baseURL,
    headers: getHeaders,
    fetch: options.fetch,
  });
  return provider;
}

export const melara = createMelara({ compatibility: 'strict' });
