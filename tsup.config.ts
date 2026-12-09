import { readFileSync } from 'node:fs';
import { defineConfig } from 'tsup';

const package_ = JSON.parse(
  readFileSync(new URL('package.json', import.meta.url), 'utf8'),
);

const shared = {
  format: ['esm'] as Array<'esm'>,
  dts: true,
  sourcemap: true,
  esbuildOptions(options: {
    minifyWhitespace?: boolean;
    sourcesContent?: boolean;
  }) {
    options.minifyWhitespace = true;
    options.sourcesContent = false;
  },
  define: {
    __PACKAGE_VERSION__: JSON.stringify(package_.version),
  },
};

export default defineConfig([
  {
    entry: ['src/index.ts'],
    ...shared,
  },
  {
    entry: ['src/internal/index.ts'],
    outDir: 'dist/internal',
    ...shared,
  },
  {
    entry: ['src/testing/index.ts'],
    outDir: 'dist/testing',
    ...shared,
  },
]);
