import { z } from 'zod/v4';
import { MelaraErrorResponseSchema } from '../schemas/error-response';

export const MelaraResponsesUsageSchema = z
  .object({
    input_tokens: z.number().nullish(),
    output_tokens: z.number().nullish(),
    total_tokens: z.number().nullish(),
    input_tokens_details: z
      .object({
        cached_tokens: z.number().nullish(),
        cache_write_tokens: z.number().nullish(),
        cache_write_tokens_details: z
          .object({
            ttl_30m_tokens: z.number().nullish(),
            ttl_12h_tokens: z.number().nullish(),
          })
          .passthrough()
          .nullish(),
      })
      .passthrough()
      .nullish(),
    server_tool_use_details: z
      .object({
        web_fetch_requests: z.number().nullish(),
        web_search_requests: z.number().nullish(),
      })
      .passthrough()
      .nullish(),
    output_tokens_details: z
      .object({
        reasoning_tokens: z.number().nullish(),
      })
      .passthrough()
      .nullish(),
    cost: z.number().nullish(),
    cost_details: z
      .object({
        upstream_inference_cost: z.number().nullish(),
      })
      .passthrough()
      .nullish(),
  })
  .passthrough();

export type MelaraResponsesUsage = z.infer<typeof MelaraResponsesUsageSchema>;

export const MelaraResponsesAnnotationSchema = z
  .object({
    type: z.string(),
    url: z.string().optional(),
    title: z.string().optional(),
    start_index: z.number().optional(),
    end_index: z.number().optional(),
    file_id: z.string().optional(),
    filename: z.string().optional(),
    container_id: z.string().optional(),
    index: z.number().optional(),
  })
  .passthrough();

export type MelaraResponsesAnnotation = z.infer<
  typeof MelaraResponsesAnnotationSchema
>;

export const MelaraResponsesOutputItemSchema = z
  .object({
    type: z.string(),
    id: z.string().optional(),
    role: z.string().optional(),
    status: z.string().optional(),
    content: z
      .array(
        z
          .object({
            type: z.string(),
            text: z.string().optional(),
            refusal: z.string().optional(),
            annotations: z.array(MelaraResponsesAnnotationSchema).optional(),
          })
          .passthrough(),
      )
      .optional(),
    summary: z
      .array(
        z
          .object({
            type: z.string().optional(),
            text: z.string().optional(),
          })
          .passthrough(),
      )
      .optional(),
    encrypted_content: z.string().nullish(),
    call_id: z.string().optional(),
    name: z.string().optional(),
    arguments: z.string().optional(),
    server_label: z.string().optional(),
    result: z.string().nullish(),
    output_format: z.string().optional(),
  })
  .passthrough();

export type MelaraResponsesOutputItem = z.infer<
  typeof MelaraResponsesOutputItemSchema
>;

const MelaraResponsesSuccessSchema = z
  .object({
    id: z.string().optional(),
    model: z.string().optional(),
    provider: z.string().optional(),
    status: z.string().optional(),
    incomplete_details: z
      .object({
        reason: z.string().nullish(),
      })
      .passthrough()
      .nullish(),
    error: z
      .object({
        code: z.union([z.string(), z.number()]).nullish(),
        message: z.string().optional(),
      })
      .passthrough()
      .nullish(),
    output: z.array(MelaraResponsesOutputItemSchema).default([]),
    usage: MelaraResponsesUsageSchema.nullish(),
  })
  .passthrough();

export const MelaraResponsesResultSchema = z.union([
  MelaraErrorResponseSchema,
  MelaraResponsesSuccessSchema,
]);

export type MelaraResponsesSuccess = z.infer<
  typeof MelaraResponsesSuccessSchema
>;

const MelaraResponsesStreamPayloadSchema = z
  .object({
    type: z.string(),
    sequence_number: z.number().optional(),
    response: MelaraResponsesSuccessSchema.optional(),
    item: MelaraResponsesOutputItemSchema.optional(),
    item_id: z.string().optional(),
    output_index: z.number().optional(),
    content_index: z.number().optional(),
    summary_index: z.number().optional(),
    delta: z.string().optional(),
    text: z.string().optional(),
    arguments: z.string().optional(),
    annotation: MelaraResponsesAnnotationSchema.optional(),
    code: z.union([z.string(), z.number()]).nullish(),
    message: z.string().optional(),
    error: z
      .object({
        code: z.union([z.string(), z.number()]).nullish(),
        message: z.string().optional(),
      })
      .passthrough()
      .nullish(),
  })
  .passthrough();

export type MelaraResponsesStreamPayload = z.infer<
  typeof MelaraResponsesStreamPayloadSchema
>;

export const MelaraResponsesStreamEventSchema = z.union([
  MelaraErrorResponseSchema,
  MelaraResponsesStreamPayloadSchema,
]);
