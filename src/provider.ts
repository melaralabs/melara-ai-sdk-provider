import type { ProviderV4 } from '@ai-sdk/provider';
import type { MelaraRealtimeFactory } from './realtime/melara-realtime-factory';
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

import {
  loadApiKey,
  loadOptionalSetting,
  withoutTrailingSlash,
} from '@ai-sdk/provider-utils';
import { MelaraChatLanguageModel } from './chat';
import { DEFAULT_BASE_URL } from './defaults';
import { MelaraEmbeddingModel } from './embedding';
import { MelaraImageModel } from './image';
import { createMelaraRealtimeFactory } from './realtime/melara-realtime-factory';
import { MelaraResponsesLanguageModel } from './responses';
import { MelaraSpeechModel } from './speech';
import { MelaraTranscriptionModel } from './transcription';
import { removeUndefinedEntries } from './utils/remove-undefined';
import { withUserAgentSuffix } from './utils/with-user-agent-suffix';
import { VERSION } from './version';

export type {
  MelaraChatModelId,
  MelaraChatSettings,
  MelaraEmbeddingModelId,
  MelaraEmbeddingSettings,
  MelaraImageModelId,
  MelaraImageSettings,
  MelaraRealtimeFactory,
  MelaraResponsesModelId,
  MelaraResponsesSettings,
  MelaraSpeechModelId,
  MelaraSpeechSettings,
  MelaraTranscriptionModelId,
  MelaraTranscriptionSettings,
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
    });

  const audioConfig = {
    url: ({ path }: { path: string }) => `${baseURL}${path}`,
    headers: getHeaders,
    fetch: options.fetch,
    extraBody: options.extraBody,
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
  provider.experimental_realtime = createMelaraRealtimeFactory({
    provider: 'melara.realtime',
    baseURL,
    headers: getHeaders,
    fetch: options.fetch,
  });
  return provider;
}

export const melara = createMelara({ compatibility: 'strict' });
