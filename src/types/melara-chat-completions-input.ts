import type { FileAnnotation } from '../schemas/provider-metadata';
import type { ReasoningDetailUnion } from '../schemas/reasoning-details';

// Type for Melara Cache Control following Anthropic's pattern
export type MelaraCacheControl = { type: 'ephemeral' };

export type MelaraChatCompletionsInput = Array<ChatCompletionMessageParam>;

export type ChatCompletionMessageParam =
  | ChatCompletionSystemMessageParam
  | ChatCompletionUserMessageParam
  | ChatCompletionAssistantMessageParam
  | ChatCompletionToolMessageParam;

export interface ChatCompletionSystemMessageParam {
  role: 'system';
  content: Array<ChatCompletionContentPartText>;
}

export interface ChatCompletionUserMessageParam {
  role: 'user';
  content: string | Array<ChatCompletionContentPart>;
  cache_control?: MelaraCacheControl;
}

export type ChatCompletionContentPart =
  | ChatCompletionContentPartText
  | ChatCompletionContentPartImage
  | ChatCompletionContentPartFile
  | ChatCompletionContentPartInputAudio
  | ChatCompletionContentPartVideo;

export interface ChatCompletionContentPartFile {
  type: 'file';
  file: {
    filename?: string;
    file_data?: string;
    file_id?: string;
  };
  cache_control?: MelaraCacheControl;
}

export interface ChatCompletionContentPartImage {
  type: 'image_url';
  image_url: {
    url: string;
    detail?: 'auto' | 'low' | 'high' | 'original';
  };
  cache_control?: MelaraCacheControl;
}

export interface ChatCompletionContentPartText {
  type: 'text';
  text: string;
  reasoning?: string | null;
  cache_control?: MelaraCacheControl;
}

export interface ChatCompletionContentPartVideo {
  type: 'video_url';
  video_url: {
    url: string;
    processing?: 'agentic' | 'static';
  };
  cache_control?: MelaraCacheControl;
}

export const MELARA_AUDIO_FORMATS = [
  'wav',
  'mp3',
  'aiff',
  'aac',
  'ogg',
  'flac',
  'm4a',
  'pcm16',
  'pcm24',
] as const;

export type MelaraAudioFormat = (typeof MELARA_AUDIO_FORMATS)[number];

export interface ChatCompletionContentPartInputAudio {
  type: 'input_audio';
  input_audio: {
    data: string;
    format: MelaraAudioFormat;
  };
  cache_control?: MelaraCacheControl;
}

export interface ChatCompletionAssistantMessageParam {
  role: 'assistant';
  content?: string | Array<ChatCompletionContentPartText> | null;
  reasoning?: string | null;
  reasoning_details?: ReasoningDetailUnion[];
  annotations?: FileAnnotation[];
  tool_calls?: Array<ChatCompletionMessageToolCall>;
  cache_control?: MelaraCacheControl;
}

export interface ChatCompletionMessageToolCall {
  type: 'function';
  id: string;
  function: {
    arguments: string;
    name: string;
  };
}

export interface ChatCompletionToolMessageParam {
  role: 'tool';
  content: string | Array<ChatCompletionContentPart>;
  tool_call_id: string;
  name?: string;
  cache_control?: MelaraCacheControl;
}
