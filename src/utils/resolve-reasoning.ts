import type {
  LanguageModelV4CallOptions,
  SharedV4ProviderOptions,
} from '@ai-sdk/provider';
import type { MelaraChatSettings } from '../types/melara-chat-settings';

import { isCustomReasoning } from '@ai-sdk/provider-utils';

export function resolveReasoning({
  reasoning,
  settingsReasoning,
  providerOptions,
}: {
  reasoning: LanguageModelV4CallOptions['reasoning'];
  settingsReasoning: MelaraChatSettings['reasoning'];
  providerOptions: SharedV4ProviderOptions | undefined;
}): MelaraChatSettings['reasoning'] {
  if (
    !isCustomReasoning(reasoning) ||
    providerOptions?.melara?.reasoning_effort !== undefined
  ) {
    return settingsReasoning;
  }
  return {
    enabled: settingsReasoning?.enabled,
    exclude: settingsReasoning?.exclude,
    effort: reasoning,
  };
}
