import type { MelaraSharedSettings } from '..';
import type { MelaraProviderPreferences } from './melara-api-types';

export type MelaraImageModelId = string;

export type MelaraImageSettings = {
  /**
   * Request routing constraints and data retention preferences.
   */
  provider?: MelaraProviderPreferences;
} & MelaraSharedSettings;
