import type { LanguageModelV4ProviderTool } from '@ai-sdk/provider';

export const MELARA_SERVER_TOOL_NAMES = [
  'web_search',
  'web_fetch',
  'advisor',
  'subagent',
  'fusion',
  'apply_patch',
  'files',
  'image_generation',
  'datetime',
  'docs_search',
  'tool_search',
  'search_models',
] as const;

export type MelaraServerToolName = (typeof MELARA_SERVER_TOOL_NAMES)[number];
export type MelaraServerToolId = `melara.${MelaraServerToolName}`;
export type MelaraServerToolApiType = `melara:${MelaraServerToolName}`;

export type MelaraServerToolReasoningParams = {
  effort?: 'xhigh' | 'high' | 'medium' | 'low' | 'minimal' | 'none';
  maxTokens?: number;
  max_tokens?: number;
};

export type MelaraWebSearchToolParams = {
  maxUses?: number;
  max_uses?: number;
  allowedDomains?: string[];
  allowed_domains?: string[];
  blockedDomains?: string[];
  blocked_domains?: string[];
  [key: string]: unknown;
};

export type MelaraWebFetchToolParams = {
  maxUses?: number;
  max_uses?: number;
  maxContentTokens?: number;
  max_content_tokens?: number;
  allowedDomains?: string[];
  allowed_domains?: string[];
  blockedDomains?: string[];
  blocked_domains?: string[];
  [key: string]: unknown;
};

export type MelaraAdvisorToolParams = {
  name?: string;
  model?: string;
  instructions?: string;
  forwardTranscript?: boolean;
  forward_transcript?: boolean;
  maxCompletionTokens?: number;
  max_completion_tokens?: number;
  reasoning?: MelaraServerToolReasoningParams;
  temperature?: number;
  [key: string]: unknown;
};

export type MelaraSubagentToolParams = {
  name?: string;
  model?: string;
  instructions?: string;
  tools?: Array<Record<string, unknown>>;
  maxToolCalls?: number;
  max_tool_calls?: number;
  maxCompletionTokens?: number;
  max_completion_tokens?: number;
  reasoning?: MelaraServerToolReasoningParams;
  temperature?: number;
  [key: string]: unknown;
};

export type MelaraFusionToolParams = {
  analysisModels?: string[];
  analysis_models?: string[];
  model?: string;
  maxToolCalls?: number;
  max_tool_calls?: number;
  maxCompletionTokens?: number;
  max_completion_tokens?: number;
  reasoning?: MelaraServerToolReasoningParams;
  temperature?: number;
  tools?: Array<Record<string, unknown>>;
  [key: string]: unknown;
};

export type MelaraApplyPatchToolParams = {
  engine?: 'auto' | 'native' | 'melara';
  [key: string]: unknown;
};

export type MelaraFilesToolParams = Record<string, unknown>;

export type MelaraImageGenerationToolParams = {
  model?: string;
  quality?: string;
  size?: string;
  aspectRatio?: string;
  aspect_ratio?: string;
  background?: string;
  moderation?: string;
  outputFormat?: 'jpeg' | 'png' | 'webp';
  output_format?: 'jpeg' | 'png' | 'webp';
  outputCompression?: number;
  output_compression?: number;
  [key: string]: unknown;
};

export type MelaraDatetimeToolParams = {
  timezone?: string;
  [key: string]: unknown;
};

export type MelaraDocsSearchToolParams = Record<string, unknown>;

export type MelaraToolSearchToolParams = {
  maxResults?: number;
  max_results?: number;
  engine?: 'melara';
  [key: string]: unknown;
};

export type MelaraSearchModelsToolParams = {
  maxResults?: number;
  max_results?: number;
  [key: string]: unknown;
};

export type MelaraServerToolParamsMap = {
  web_search: MelaraWebSearchToolParams;
  web_fetch: MelaraWebFetchToolParams;
  advisor: MelaraAdvisorToolParams;
  subagent: MelaraSubagentToolParams;
  fusion: MelaraFusionToolParams;
  apply_patch: MelaraApplyPatchToolParams;
  files: MelaraFilesToolParams;
  image_generation: MelaraImageGenerationToolParams;
  datetime: MelaraDatetimeToolParams;
  docs_search: MelaraDocsSearchToolParams;
  tool_search: MelaraToolSearchToolParams;
  search_models: MelaraSearchModelsToolParams;
};

export function melaraServerTool<TName extends MelaraServerToolName>(
  name: TName,
  params?: MelaraServerToolParamsMap[TName],
): LanguageModelV4ProviderTool {
  return {
    type: 'provider',
    id: `melara.${name}`,
    name,
    args: (params ?? {}) as Record<string, unknown>,
  };
}

export const melaraServerTools = {
  webSearch: (params?: MelaraWebSearchToolParams) =>
    melaraServerTool('web_search', params),
  webFetch: (params?: MelaraWebFetchToolParams) =>
    melaraServerTool('web_fetch', params),
  advisor: (params?: MelaraAdvisorToolParams) =>
    melaraServerTool('advisor', params),
  subagent: (params?: MelaraSubagentToolParams) =>
    melaraServerTool('subagent', params),
  fusion: (params?: MelaraFusionToolParams) =>
    melaraServerTool('fusion', params),
  applyPatch: (params?: MelaraApplyPatchToolParams) =>
    melaraServerTool('apply_patch', params),
  files: (params?: MelaraFilesToolParams) => melaraServerTool('files', params),
  imageGeneration: (params?: MelaraImageGenerationToolParams) =>
    melaraServerTool('image_generation', params),
  datetime: (params?: MelaraDatetimeToolParams) =>
    melaraServerTool('datetime', params),
  docsSearch: (params?: MelaraDocsSearchToolParams) =>
    melaraServerTool('docs_search', params),
  toolSearch: (params?: MelaraToolSearchToolParams) =>
    melaraServerTool('tool_search', params),
  searchModels: (params?: MelaraSearchModelsToolParams) =>
    melaraServerTool('search_models', params),
} as const;
