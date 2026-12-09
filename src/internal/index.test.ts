import { describe, expect, it } from 'vitest';
import * as internal from './index';

describe('internal exports', () => {
  it('exports the internal provider models and utilities', () => {
    expect(internal.MelaraChatLanguageModel).toBeTypeOf('function');
    expect(internal.MelaraImageModel).toBeTypeOf('function');
    expect(internal.MelaraEmbeddingModel).toBeTypeOf('function');
  });
});
