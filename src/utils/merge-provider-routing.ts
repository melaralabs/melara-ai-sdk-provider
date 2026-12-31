function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

export function mergeProviderRouting(
  ...sources: unknown[]
): Record<string, unknown> | undefined {
  let merged: Record<string, unknown> | undefined;
  for (const source of sources) {
    if (source === undefined) {
      continue;
    }
    if (source === null) {
      merged = undefined;
      continue;
    }
    if (!isPlainObject(source)) {
      continue;
    }
    const next: Record<string, unknown> = merged ? { ...merged } : {};
    for (const [key, value] of Object.entries(source)) {
      if (value !== undefined && !UNSAFE_KEYS.has(key)) {
        next[key] = value;
      }
    }
    merged = next;
  }
  return merged;
}

export function applyMergedProviderRouting(
  body: Record<string, unknown>,
  ...sources: unknown[]
): Record<string, unknown> {
  const merged = mergeProviderRouting(...sources);
  if (merged !== undefined) {
    body.provider = merged;
  } else {
    delete body.provider;
  }
  return body;
}
