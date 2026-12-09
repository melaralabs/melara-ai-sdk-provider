import { z } from 'zod/v4';
import { MelaraErrorResponseSchema } from '../schemas/error-response';

const melaraEmbeddingUsageSchema = z.object({
  prompt_tokens: z.number(),
  total_tokens: z.number(),
  cost: z.number().optional(),
});

const melaraEmbeddingDataSchema = z.object({
  object: z.literal('embedding'),
  embedding: z.array(z.number()),
  index: z.number().optional(),
});

const melaraEmbeddingSuccessSchema = z.object({
  id: z.string().optional(),
  object: z.literal('list'),
  data: z.array(melaraEmbeddingDataSchema),
  model: z.string(),
  provider: z.string().optional(),
  usage: melaraEmbeddingUsageSchema.optional(),
});

export const MelaraEmbeddingResponseSchema = z.union([
  MelaraErrorResponseSchema,
  melaraEmbeddingSuccessSchema,
]);

export type MelaraEmbeddingResponse = z.infer<
  typeof melaraEmbeddingSuccessSchema
>;
