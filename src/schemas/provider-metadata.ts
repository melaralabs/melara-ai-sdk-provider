import { z } from 'zod/v4';
import {
  ReasoningDetailArraySchema,
  ReasoningDetailUnionSchema,
} from './reasoning-details';

/**
 * Schema for file annotations from FileParserPlugin
 */
export const FileAnnotationSchema = z
  .object({
    type: z.literal('file'),
    file: z
      .object({
        hash: z.string(),
        name: z.string(),
        content: z
          .array(
            z
              .object({
                type: z.string(),
                text: z.string().optional(),
              })
              .catchall(z.any()),
          )
          .optional(),
      })
      .catchall(z.any()),
  })
  .catchall(z.any());

export type FileAnnotation = z.infer<typeof FileAnnotationSchema>;

/**
 * Schema for Melara provider metadata attached to responses
 */
export const MelaraProviderMetadataSchema = z
  .object({
    provider: z.string(),
    reasoning_details: z.array(ReasoningDetailUnionSchema).optional(),
    annotations: z.array(FileAnnotationSchema).optional(),
    usage: z
      .object({
        promptTokens: z.number(),
        promptTokensDetails: z
          .object({
            cachedTokens: z.number(),
          })
          .catchall(z.any())
          .optional(),
        completionTokens: z.number(),
        completionTokensDetails: z
          .object({
            reasoningTokens: z.number(),
          })
          .catchall(z.any())
          .optional(),
        totalTokens: z.number(),
        cost: z.number().optional(),
        costDetails: z
          .object({
            upstreamInferenceCost: z.number(),
          })
          .catchall(z.any())
          .optional(),
      })
      .catchall(z.any()),
  })
  .catchall(z.any());

export type MelaraProviderMetadata = z.infer<
  typeof MelaraProviderMetadataSchema
>;

/**
 * Schema for parsing provider options that may contain reasoning_details and annotations
 */
export const MelaraProviderOptionsSchema = z
  .object({
    melara: z
      .object({
        // Use ReasoningDetailArraySchema (with unknown fallback) instead of
        // z.array(ReasoningDetailUnionSchema) so that a single malformed entry
        // (e.g., a future format not yet in the enum) is individually dropped
        // rather than causing the entire array to fail parsing.
        reasoning_details: ReasoningDetailArraySchema.optional(),
        annotations: z.array(FileAnnotationSchema).optional(),
      })
      .optional(),
  })
  .optional();
