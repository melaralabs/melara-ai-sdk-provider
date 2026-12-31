import type { MelaraSharedSettings } from '..';
import type { MelaraProviderPreferences } from './melara-api-types';

export type MelaraEmbeddingModelId = string;

export type MelaraEmbeddingSettings = {
  /**
   * A unique identifier representing your end-user, which can help Melara to
   * monitor and detect abuse.
   */
  user?: string;

  /** Optional number of output dimensions for models that support truncation. */
  dimensions?: number;

  /**
   * Request routing constraints and data retention preferences.
   */
  provider?: MelaraProviderPreferences;
} & MelaraSharedSettings;
