export type MelaraSpeechModelId = string;

export type MelaraTranscriptionModelId = string;

export type MelaraAudioSettings = {
  /** A unique identifier representing your end-user. */
  user?: string;

  /** Additional fields to send with the request. */
  extraBody?: Record<string, unknown>;

  /** Names of guardrails saved in your workspace. They add to your
   * key and workspace rules and can never lift them. */
  guardrails?: string[];
};

export type MelaraSpeechSettings = MelaraAudioSettings;

export type MelaraTranscriptionSettings = MelaraAudioSettings;
