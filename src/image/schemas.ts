import { z } from 'zod/v4';

export const MelaraImageResponseSchema = z
  .object({
    created: z.number().optional(),
    expires_at: z.number().nullish(),
    data: z.array(
      z
        .object({
          b64_json: z.string().nullish(),
          url: z.string().nullish(),
          media_type: z.string().nullish(),
        })
        .passthrough(),
    ),
    // Normalize counters here so the existing adapter owns one usage shape.
    usage: z
      .union([
        z
          .object({
            input_tokens: z.number(),
            output_tokens: z.number(),
            total_tokens: z.number(),
          })
          .passthrough()
          .transform((usage) => ({
            ...usage,
            prompt_tokens: usage.input_tokens,
            completion_tokens: usage.output_tokens,
          })),
        z
          .object({
            prompt_tokens: z.number(),
            completion_tokens: z.number(),
            total_tokens: z.number(),
          })
          .passthrough(),
      ])
      .nullish(),
  })
  .passthrough();

export type MelaraImageResponse = z.infer<typeof MelaraImageResponseSchema>;
