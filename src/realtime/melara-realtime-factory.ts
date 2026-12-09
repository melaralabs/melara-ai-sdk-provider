// packages/openai/src/realtime/openai-realtime-factory.ts at
// c60b9d321bb7961679b604b3d06a3f282469c373 (ai@7.0.103, Apache-2.0).
import type { Experimental_RealtimeFactoryV4 as RealtimeFactoryV4 } from '@ai-sdk/provider';
import type { MelaraRealtimeModelConfig } from './melara-realtime-model';

import { MelaraRealtimeModel } from './melara-realtime-model';

export interface MelaraRealtimeFactory extends RealtimeFactoryV4 {
  (modelId: string): MelaraRealtimeModel;
}

export function createMelaraRealtimeFactory(
  config: MelaraRealtimeModelConfig,
): MelaraRealtimeFactory {
  const createModel = (modelId: string) =>
    new MelaraRealtimeModel(modelId, config);

  return Object.assign(createModel, {
    getToken: async (
      options: Parameters<RealtimeFactoryV4['getToken']>[0] & {
        abortSignal?: AbortSignal;
      },
    ) => {
      const secret = await createModel(options.model).doCreateClientSecret({
        sessionConfig: options.sessionConfig,
        expiresAfterSeconds: options.expiresAfterSeconds,
        ...(options.abortSignal !== undefined
          ? { abortSignal: options.abortSignal }
          : {}),
      } as Parameters<MelaraRealtimeModel['doCreateClientSecret']>[0]);
      return {
        token: secret.token,
        url: secret.url,
        expiresAt: secret.expiresAt,
      };
    },
  });
}
