// packages/openai/src/realtime/openai-realtime-model.ts at
// c60b9d321bb7961679b604b3d06a3f282469c373 (ai@7.0.103, Apache-2.0).

import type {
  Experimental_RealtimeModelV4 as RealtimeModelV4,
  Experimental_RealtimeModelV4ClientEvent as RealtimeModelV4ClientEvent,
  Experimental_RealtimeModelV4ClientSecretOptions as RealtimeModelV4ClientSecretOptions,
  Experimental_RealtimeModelV4ClientSecretResult as RealtimeModelV4ClientSecretResult,
  Experimental_RealtimeModelV4ServerEvent as RealtimeModelV4ServerEvent,
  Experimental_RealtimeModelV4SessionConfig as RealtimeModelV4SessionConfig,
} from '@ai-sdk/provider';
import type { FetchFunction } from '@ai-sdk/provider-utils';

import { APICallError } from '@ai-sdk/provider';
import messages from '../locales/en.json';
import {
  MelaraAPIError,
  MelaraErrorResponseSchema,
} from '../schemas/error-response';
import { withRetryRule } from '../utils/retry-rule';
import {
  buildMelaraSessionConfig,
  parseMelaraRealtimeServerEvent,
  serializeMelaraRealtimeClientEvent,
} from './melara-realtime-event-mapper';

export type MelaraRealtimeModelConfig = {
  provider: string;
  baseURL: string;
  headers: () => Record<string, string | undefined>;
  fetch?: FetchFunction;
};

/** The Realtime WebSocket address for one model under an inference base that includes `/v1`. */
export function melaraRealtimeURL(baseURL: string, modelId: string): string {
  const url = new URL(`${baseURL}/realtime`);
  url.protocol =
    url.protocol === 'http:' || url.protocol === 'ws:' ? 'ws:' : 'wss:';
  url.searchParams.set('model', modelId);
  return url.toString();
}

export class MelaraRealtimeModel implements RealtimeModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly provider: string;
  readonly modelId: string;

  private readonly config: MelaraRealtimeModelConfig;

  constructor(modelId: string, config: MelaraRealtimeModelConfig) {
    this.modelId = modelId;
    this.provider = config.provider;
    this.config = config;
  }

  async doCreateClientSecret(
    options: RealtimeModelV4ClientSecretOptions,
  ): Promise<RealtimeModelV4ClientSecretResult> {
    const fetchFn = this.config.fetch ?? fetch;
    const url = `${this.config.baseURL}/realtime/client_secrets`;
    // The gateway keeps no session settings with a secret; the browser applies them with its session.update.
    const body = {
      session: { type: 'realtime', model: this.modelId },
      ...(options.expiresAfterSeconds != null
        ? {
            expires_after: {
              anchor: 'created_at',
              seconds: options.expiresAfterSeconds,
            },
          }
        : {}),
    };

    const abortSignal = (options as { abortSignal?: AbortSignal }).abortSignal;
    const requestHeaders: Record<string, string> = {};
    for (const [key, val] of Object.entries(this.config.headers())) {
      if (val !== undefined) {
        requestHeaders[key] = val;
      }
    }
    requestHeaders['Content-Type'] = 'application/json';
    return withRetryRule(async () => {
      let response: Response;
      try {
        response = await fetchFn(url, {
          method: 'POST',
          headers: requestHeaders,
          body: JSON.stringify(body),
          ...(abortSignal !== undefined ? { signal: abortSignal } : {}),
        });
      } catch (cause) {
        if (abortSignal?.aborted) {
          throw cause;
        }
        throw new APICallError({
          message: messages.errors.realtimeNetwork,
          url,
          requestBodyValues: body,
          isRetryable: false,
          cause,
        });
      }

      const responseHeaders: Record<string, string> = {};
      response.headers.forEach((value, key) => {
        responseHeaders[key.toLowerCase()] = value;
      });
      const text = await response.text();
      if (!response.ok) {
        let parsedError: unknown;
        try {
          parsedError = JSON.parse(text);
        } catch {
          parsedError = undefined;
        }
        if (MelaraErrorResponseSchema.safeParse(parsedError).success) {
          throw new MelaraAPIError({
            message: messages.errors.realtimeClientSecret.replace(
              '{status}',
              String(response.status),
            ),
            url,
            requestBodyValues: body,
            statusCode: response.status,
            responseHeaders,
            responseBody: text,
            data: parsedError,
          });
        }
        throw new APICallError({
          message: messages.errors.realtimeClientSecret.replace(
            '{status}',
            String(response.status),
          ),
          url,
          requestBodyValues: body,
          statusCode: response.status,
          responseHeaders,
          responseBody: text,
        });
      }

      let data: unknown;
      try {
        data = JSON.parse(text);
      } catch (cause) {
        throw new APICallError({
          message: messages.errors.realtimeClientSecret.replace(
            '{status}',
            String(response.status),
          ),
          url,
          requestBodyValues: body,
          statusCode: response.status,
          responseHeaders,
          responseBody: text,
          cause,
        });
      }
      const value =
        typeof data === 'object' && data !== null
          ? Reflect.get(data, 'value')
          : undefined;
      const expiresAt =
        typeof data === 'object' && data !== null
          ? Reflect.get(data, 'expires_at')
          : undefined;
      if (typeof value !== 'string' || value.length === 0) {
        throw new APICallError({
          message: messages.errors.realtimeClientSecret.replace(
            '{status}',
            String(response.status),
          ),
          url,
          requestBodyValues: body,
          statusCode: response.status,
          responseHeaders,
          responseBody: text,
        });
      }
      return {
        token: value,
        url: melaraRealtimeURL(this.config.baseURL, this.modelId),
        expiresAt:
          typeof expiresAt === 'number' && Number.isFinite(expiresAt)
            ? expiresAt
            : undefined,
      };
    });
  }

  getWebSocketConfig(options: { token: string; url: string }): {
    url: string;
    protocols?: string[];
  } {
    return {
      url: options.url,
      protocols: ['realtime', `openai-insecure-api-key.${options.token}`],
    };
  }

  parseServerEvent(raw: unknown): RealtimeModelV4ServerEvent {
    return parseMelaraRealtimeServerEvent(raw);
  }

  serializeClientEvent(event: RealtimeModelV4ClientEvent): unknown {
    return serializeMelaraRealtimeClientEvent(event, this.modelId);
  }

  buildSessionConfig(
    config: RealtimeModelV4SessionConfig,
  ): Record<string, unknown> {
    return buildMelaraSessionConfig(config, this.modelId);
  }
}
