import { z } from 'zod/v4';

export const MelaraTranscriptionResponseSchema = z
  .object({
    text: z.string(),
    language: z.string().nullish(),
    duration: z.number().nullish(),
    segments: z
      .array(
        z
          .object({
            text: z.string(),
            start: z.number(),
            end: z.number(),
          })
          .passthrough(),
      )
      .nullish(),
    words: z
      .array(
        z
          .object({
            word: z.string(),
            start: z.number(),
            end: z.number(),
          })
          .passthrough(),
      )
      .nullish(),
    usage: z
      .object({
        cost: z.number().nullish(),
        seconds: z.number().nullish(),
      })
      .passthrough()
      .nullish(),
  })
  .passthrough();
