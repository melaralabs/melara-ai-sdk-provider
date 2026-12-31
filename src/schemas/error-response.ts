import { APICallError } from '@ai-sdk/provider';
import { createJsonErrorResponseHandler } from '@ai-sdk/provider-utils';
import { z } from 'zod/v4';
import messages from '../locales/en.json';

export const MelaraErrorObjectSchema = z
  .object({
    code: z.union([z.string(), z.number()]).nullable().optional().default(null),
    message: z.string().optional().default(messages.errors.unknown),
    type: z.string().nullable().optional().default(null),
    param: z.unknown().nullable().optional().default(null),
  })
  .passthrough();

const MelaraErrorEnvelopeSchema = z
  .object({
    error: MelaraErrorObjectSchema,
    user_id: z.string().optional(),
  })
  .passthrough();

const MelaraDetailErrorEnvelopeSchema = z
  .object({
    detail: MelaraErrorEnvelopeSchema,
    user_id: z.string().optional(),
  })
  .passthrough()
  .transform((value) => ({
    ...value,
    error: value.detail.error,
  }));

export const MelaraErrorResponseSchema = z.union([
  MelaraErrorEnvelopeSchema,
  MelaraDetailErrorEnvelopeSchema,
]);

export type MelaraErrorData = z.infer<typeof MelaraErrorResponseSchema>;

export function extractErrorMessage(data: MelaraErrorData): string {
  const code = data.error.code;
  const metadata = data.error.metadata;
  const reason: unknown =
    typeof metadata === 'object' && metadata !== null
      ? Reflect.get(metadata, 'reason')
      : undefined;
  if (code === 'no_credits' && reason === 'in_flight_budget_exhausted') {
    return messages.errors.inFlightBudget;
  }
  if (code === 'no_credits' && reason === 'weight_exceeds_budget') {
    return messages.errors.weightExceedsBudget;
  }
  switch (code) {
    case 'no_credits':
    case 'credits_exhausted':
    case 'files_disabled':
    case 'route_not_allowed':
    case 'unauthorized':
    case 'rate_limit_exceeded':
      return messages.errors[code];
    case 'guardrail_blocked':
      return messages.errors.guardrailBlocked;
    default:
      return messages.errors.unknown;
  }
}

export class MelaraAPIError extends APICallError {
  readonly code: string | number | null;

  constructor(options: ConstructorParameters<typeof APICallError>[0]) {
    const parsed = MelaraErrorResponseSchema.safeParse(options.data);
    super({
      ...options,
      message: parsed.success
        ? extractErrorMessage(parsed.data)
        : messages.errors.unknown,
    });
    this.name = 'MelaraAPIError';
    this.code = parsed.success ? parsed.data.error.code : null;
  }
}

const failedResponseHandler = createJsonErrorResponseHandler({
  errorSchema: MelaraErrorResponseSchema,
  errorToMessage: extractErrorMessage,
});

export const melaraFailedResponseHandler: typeof failedResponseHandler = async (
  options,
) => {
  const result = await failedResponseHandler(options);
  const error = result.value;
  return {
    ...result,
    value: new MelaraAPIError({
      message: error.message,
      url: error.url,
      requestBodyValues: error.requestBodyValues,
      statusCode: error.statusCode,
      responseHeaders: error.responseHeaders,
      responseBody: error.responseBody,
      isRetryable: error.isRetryable,
      data: error.data,
      cause: error.cause,
    }),
  };
};
