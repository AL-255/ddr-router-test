// The Pages artifact is restricted to these static files and the WASM build.
import { mkdirSync, copyFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

process.chdir(fileURLToPath(new URL('.', import.meta.url)));
mkdirSync('dist', { recursive: true });
if (!process.argv.includes('--static-only')) execFileSync(process.env.EMXX || 'em++', [
  '../src/ddr_router/xp/native_octilinear.cpp', '-std=c++17', '-O3', '-fexceptions',
  '-sMODULARIZE=1', '-sEXPORT_ES6=1', '-sINVOKE_RUN=0', '-sENVIRONMENT=worker,node',
  '-sSTACK_SIZE=4194304', '-sINITIAL_MEMORY=33554432', '-sALLOW_MEMORY_GROWTH=1',
  '-sEXPORTED_RUNTIME_METHODS=FS,callMain', '-o', 'dist/router.mjs',
], { stdio: 'inherit' });

if (!process.argv.includes('--wasm-only')) {
  for (const name of ['index.html', 'styles.css', 'app.mjs', 'board.mjs', 'render.mjs',
                      'routing.mjs', 'ribbon.mjs', 'terminals.mjs', 'clearance.mjs', 'compact.mjs',
                      'lengths.mjs', 'differential.mjs', 'row.mjs', 'bank.mjs', 'tune.mjs', 'worker.mjs',
                      'catalog.mjs', 'reference.mjs', 'scenarios.mjs', 'layouts.mjs', 'zynq.json', 'kintex.json', 'icons.svg', 'LICENSE-lucide']) {
    copyFileSync(name, 'dist/' + name);
  }
}
