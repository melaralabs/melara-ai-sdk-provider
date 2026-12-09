import type { MelaraSharedSettings } from './index';
import type { MelaraChatSettings } from './melara-chat-settings';

export type MelaraResponsesModelId = string;

export type MelaraResponsesSettings = {
  /** System-level instructions applied before input items. */
  instructions?: string;

  /** Whether to allow parallel function tool calls. */
  parallelToolCalls?: boolean;

  /** Store state server-side (Melara defaults to `false`). */
  store?: boolean;

  /** Truncation strategy for long inputs. */
  truncation?: 'auto' | 'disabled';

  /** Service tier hint forwarded to the gateway. */
  serviceTier?: 'auto' | 'default' | 'flex' | 'priority';

  /** Structured-output strictness for JSON schema responses. */
  structuredOutputs?: {
    strict?: boolean;
  };

  /** Provider routing preferences (including `zdr`). */
  provider?: MelaraChatSettings['provider'];

  /** Plugin configurations forwarded to `/v1/responses`. */
  plugins?: MelaraChatSettings['plugins'];

  /** Built-in web search options. */
  web_search_options?: MelaraChatSettings['web_search_options'];

  /** Anthropic automatic prompt caching directive. */
  cache_control?: MelaraChatSettings['cache_control'];
} & MelaraSharedSettings;
