import { describe, expect, it } from 'vitest';
import messages from '../locales/en.json';
import {
  extractErrorMessage,
  MelaraErrorResponseSchema,
} from './error-response';

describe('MelaraErrorResponseSchema', () => {
  it.each([
    ['in_flight_budget_exhausted', 'inFlightBudget'],
    ['weight_exceeds_budget', 'weightExceedsBudget'],
  ] as const)('maps the gateway credit envelope reason %s without raw details', (reason, key) => {
    const data = MelaraErrorResponseSchema.parse({
      error: {
        code: 'no_credits',
        message: 'private detail',
        metadata: { reason, raw: 'private upstream detail' },
      },
    });
    expect(extractErrorMessage(data)).toBe(messages.errors[key]);
  });
  it('accepts message-only, code-only and numeric-code envelopes', () => {
    for (const error of [
      { message: 'Example' },
      { code: 'no_credits' },
      {
        code: 402,
        type: 'insufficient_quota',
        param: 'model',
        message: 'Example',
      },
    ]) {
      expect(
        MelaraErrorResponseSchema.parse({ error, metadata: 'retained' }),
      ).toMatchObject({ error, metadata: 'retained' });
    }
  });

  it.each([
    'no_credits',
    'credits_exhausted',
    'files_disabled',
    'route_not_allowed',
    'unauthorized',
    'rate_limit_exceeded',
  ] as const)('maps %s to the canonical locale message', (code) => {
    expect(
      extractErrorMessage(MelaraErrorResponseSchema.parse({ error: { code } })),
    ).toBe(messages.errors[code]);
  });

  it('uses a safe fallback for unknown codes and raw provider metadata', () => {
    const data = MelaraErrorResponseSchema.parse({
      error: {
        code: 'unknown_code',
        message: 'private detail',
        metadata: {
          provider_name: 'private provider',
          raw: { message: 'private upstream detail' },
        },
      },
    });
    expect(extractErrorMessage(data)).toBe(messages.errors.unknown);
    expect(data.error.metadata).toBeDefined();
  });
});
