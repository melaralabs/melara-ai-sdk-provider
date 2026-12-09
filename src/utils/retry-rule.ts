import { APICallError } from '@ai-sdk/provider';

// The same sets as @melara/sdk's src/lib/retries.ts. The packages publish
// separately, so each carries its own copy.
const RETRY_STATUS_CODES = new Set([429, 500, 502, 503]);
const FINAL_ERROR_CODE = 'invalid_response';
const NOT_SENT_CODES = new Set([
  'ECONNREFUSED',
  'ENOTFOUND',
  'EAI_AGAIN',
  'EHOSTUNREACH',
  'ENETUNREACH',
  'UND_ERR_CONNECT_TIMEOUT',
  'ConnectionRefused',
]);
// Half the ten second window: the AI SDK retries twice by default.
const MAX_WAIT_MS = 5_000;

export async function withRetryRule<T>(send: () => PromiseLike<T>): Promise<T> {
  try {
    return await send();
  } catch (error) {
    if (APICallError.isInstance(error)) {
      setRetryable(error, isRetryable(error));
    }
    throw error;
  }
}

export async function neverRetry<T>(send: () => PromiseLike<T>): Promise<T> {
  try {
    return await send();
  } catch (error) {
    if (APICallError.isInstance(error)) {
      setRetryable(error, false);
    }
    throw error;
  }
}

function setRetryable(error: APICallError, isRetryable: boolean): void {
  Object.assign(error, { isRetryable });
}

function isRetryable(error: APICallError): boolean {
  if (error.statusCode === undefined) {
    return neverSent(error);
  }
  return (
    RETRY_STATUS_CODES.has(error.statusCode) &&
    error.responseBody !== undefined &&
    !isFinal(error.responseBody) &&
    askedWaitMs(error.responseHeaders) <= MAX_WAIT_MS
  );
}

function neverSent(error: APICallError): boolean {
  const cause = error.cause;
  return (
    hasNotSentCode(cause) ||
    (typeof cause === 'object' &&
      cause !== null &&
      hasNotSentCode(Reflect.get(cause, 'cause')))
  );
}

function hasNotSentCode(value: unknown): boolean {
  if (typeof value !== 'object' || value === null) {
    return false;
  }
  const code: unknown = Reflect.get(value, 'code');
  if (typeof code === 'string' && NOT_SENT_CODES.has(code)) {
    return true;
  }
  const errors: unknown = Reflect.get(value, 'errors');
  return (
    Array.isArray(errors) && errors.length > 0 && errors.every(hasNotSentCode)
  );
}

function isFinal(responseBody: string | undefined): boolean {
  let body: unknown;
  try {
    body = JSON.parse(responseBody ?? '');
  } catch {
    return false;
  }
  return [body, property(body, 'detail')].some((holder) => {
    const error = property(holder, 'error');
    const message = property(error, 'message');
    return (
      property(error, 'code') === FINAL_ERROR_CODE ||
      (typeof message === 'string' && message.includes(`'${FINAL_ERROR_CODE}'`))
    );
  });
}

function property(value: unknown, key: string): unknown {
  return typeof value === 'object' && value !== null
    ? Reflect.get(value, key)
    : undefined;
}

function askedWaitMs(headers: Record<string, string> | undefined): number {
  const milliseconds = Number(headers?.['retry-after-ms'] || Number.NaN);
  if (Number.isFinite(milliseconds) && milliseconds >= 0) {
    return milliseconds;
  }
  const value = headers?.['retry-after'];
  if (!value) {
    return 0;
  }
  const seconds = Number(value);
  if (Number.isFinite(seconds)) {
    return seconds * 1000;
  }
  const date = Date.parse(value);
  return Number.isNaN(date) ? 0 : date - Date.now();
}
