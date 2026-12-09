import { InvalidArgumentError } from '@ai-sdk/provider';
import { z } from 'zod/v4';
import messages from '../locales/en.json';

const Names = z.array(z.string()).optional();

export function withGuardrails<T extends object>(
  body: T,
  ...sources: unknown[]
): T & { guardrails?: string[] } {
  const names = new Set<string>();
  for (const source of sources) {
    const given = Names.safeParse(source);
    if (!given.success) {
      throw new InvalidArgumentError({
        argument: 'guardrails',
        message: messages.errors.guardrailNames,
      });
    }
    for (const name of given.data ?? []) {
      names.add(name);
    }
  }
  return {
    ...body,
    guardrails: names.size > 0 ? [...names] : undefined,
  };
}
