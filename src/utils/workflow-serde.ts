import {
  loadApiKey,
  loadOptionalSetting,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
  withoutTrailingSlash,
} from '@ai-sdk/provider-utils';
import { DEFAULT_BASE_URL } from '../defaults';
import { VERSION } from '../version';
import { withUserAgentSuffix } from './with-user-agent-suffix';

export { WORKFLOW_DESERIALIZE, WORKFLOW_SERIALIZE };

const SECRET_HEADERS = new Set([
  'authorization',
  'proxy-authorization',
  'x-api-key',
  'x-melara-api-key',
  'x-melara-user-api-key',
  'api-key',
  'x-goog-api-key',
  'ocp-apim-subscription-key',
  'x-mcp-auth',
  'cookie',
  'set-cookie',
]);

const SECRET_HEADER_PATTERN = /key|token|secret|auth|cookie/i;
const SECRET_BODY_KEY_PATTERN =
  /^(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|authorization|secret|client[_-]?secret|password|cookie|set-cookie|bearer)$/i;

function isSecretHeader(name: string): boolean {
  const lower = name.toLowerCase();
  if (lower.startsWith('x-melara-app-')) {
    return false;
  }
  return SECRET_HEADERS.has(lower) || SECRET_HEADER_PATTERN.test(lower);
}

function sanitizeExtraBodyValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sanitizeExtraBodyValue);
  }
  if (typeof value !== 'object' || value === null) {
    return value;
  }
  const safe: Record<string, unknown> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (
      key === '__proto__' ||
      key === 'constructor' ||
      key === 'prototype' ||
      SECRET_BODY_KEY_PATTERN.test(key)
    ) {
      continue;
    }
    safe[key] = sanitizeExtraBodyValue(entry);
  }
  return safe;
}

function sanitizeExtraBody(
  extraBody?: Record<string, unknown>,
): Record<string, unknown> | undefined {
  if (!extraBody) {
    return undefined;
  }
  const safe = sanitizeExtraBodyValue(extraBody) as Record<string, unknown>;
  return Object.keys(safe).length > 0 ? safe : undefined;
}

function applyAppHeaderAliases(
  headers: Record<string, string | undefined>,
): Record<string, string | undefined> {
  const next: Record<string, string | undefined> = {};
  let hasAppName = false;
  let hasAppUrl = false;
  let titleValue: string | undefined;
  let refererValue: string | undefined;
  for (const [key, value] of Object.entries(headers)) {
    const lower = key.toLowerCase();
    if (lower === 'x-title') {
      titleValue = value;
      continue;
    }
    if (lower === 'http-referer') {
      refererValue = value;
      continue;
    }
    if (lower === 'x-melara-app-name' && value !== undefined) {
      hasAppName = true;
    }
    if (lower === 'x-melara-app-url' && value !== undefined) {
      hasAppUrl = true;
    }
    next[key] = value;
  }
  if (!hasAppName && titleValue !== undefined) {
    next['X-Melara-App-Name'] = titleValue;
  }
  if (!hasAppUrl && refererValue !== undefined) {
    next['X-Melara-App-Url'] = refererValue;
  }
  return next;
}

export type SerializableMelaraConfig = {
  baseURL?: string;
  extraBody?: Record<string, unknown>;
  appName?: string;
  appUrl?: string;
  headers?: Record<string, string>;
  compatibility?: 'strict' | 'compatible';
};

export type SerializedMelaraModel<TSettings> = {
  modelId: string;
  settings: TSettings;
  config?: SerializableMelaraConfig;
};

export function sanitizeSerializableHeaders(
  headers?: Record<string, string | undefined>,
): Record<string, string> | undefined {
  if (!headers) {
    return undefined;
  }
  const safe: Record<string, string> = {};
  for (const [key, value] of Object.entries(headers)) {
    if (value === undefined || isSecretHeader(key)) {
      continue;
    }
    safe[key] = value;
  }
  return Object.keys(safe).length > 0 ? safe : undefined;
}

export function serializeMelaraModel<TSettings>(model: {
  modelId: string;
  settings: TSettings;
  serializableConfig?: SerializableMelaraConfig;
}): SerializedMelaraModel<TSettings> {
  const safeHeaders = sanitizeSerializableHeaders(
    model.serializableConfig?.headers,
  );
  const safeExtraBody = sanitizeExtraBody(model.serializableConfig?.extraBody);
  const safeConfig = model.serializableConfig
    ? (JSON.parse(
        JSON.stringify({
          ...model.serializableConfig,
          extraBody: safeExtraBody,
          headers: safeHeaders,
        }),
      ) as SerializableMelaraConfig)
    : undefined;
  return {
    modelId: model.modelId,
    settings: JSON.parse(JSON.stringify(model.settings)) as TSettings,
    ...(safeConfig && { config: safeConfig }),
  };
}

export function defaultDeserializedConfig(
  provider: string,
  serialized?: SerializableMelaraConfig,
) {
  const baseURL = withoutTrailingSlash(
    serialized?.baseURL ??
      loadOptionalSetting({
        settingValue: undefined,
        environmentVariableName: 'MELARA_BASE_URL',
      }) ??
      DEFAULT_BASE_URL,
  ) as string;
  const safeHeaders = sanitizeSerializableHeaders(serialized?.headers);
  const safeExtraBody = sanitizeExtraBody(serialized?.extraBody);
  const serializableConfig: SerializableMelaraConfig = {
    baseURL,
    ...(safeExtraBody && { extraBody: safeExtraBody }),
    ...(serialized?.appName && { appName: serialized.appName }),
    ...(serialized?.appUrl && { appUrl: serialized.appUrl }),
    ...(safeHeaders && { headers: safeHeaders }),
    ...(serialized?.compatibility && {
      compatibility: serialized.compatibility,
    }),
  };
  return {
    provider,
    url: ({ path }: { path: string }) => `${baseURL}${path}`,
    extraBody: safeExtraBody,
    serializableConfig,
    headers: () =>
      withUserAgentSuffix(
        applyAppHeaderAliases({
          ...(serialized?.appName && {
            'X-Melara-App-Name': serialized.appName,
          }),
          ...(serialized?.appUrl && { 'X-Melara-App-Url': serialized.appUrl }),
          ...(safeHeaders ?? {}),
          Authorization: `Bearer ${loadApiKey({
            apiKey: undefined,
            environmentVariableName: 'MELARA_API_KEY',
            description: 'Melara',
          })}`,
        }),
        `ai-sdk/melara/${VERSION}`,
      ),
  };
}
