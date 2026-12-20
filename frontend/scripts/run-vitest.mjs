// Starts vitest from the frontend folder's canonical path.
//
// On Windows, a process started with a lowercase drive letter in its working
// directory (e:\...) makes vitest load itself twice: once from the lowercase
// path, and again from the uppercase project root it resolves test imports
// against. The test files then talk to a copy that is not running them, and
// every file fails with "Cannot read properties of undefined (reading
// 'config')" or "Vitest failed to find the current suite". Seen with vitest
// 4.1.12 when started from VS Code. realpathSync.native returns the path with
// the drive letter as Windows stores it, so vitest sees one path for both.
import { spawnSync } from 'node:child_process'
import { realpathSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = realpathSync.native(fileURLToPath(new URL('..', import.meta.url)))
const vitest = join(root, 'node_modules', 'vitest', 'vitest.mjs')

const result = spawnSync(process.execPath, [vitest, ...process.argv.slice(2)], {
  cwd: root,
  stdio: 'inherit',
})

if (result.error) {
  console.error(`Could not start vitest: ${result.error.message}`)
  process.exit(1)
}
process.exit(result.status ?? 1)
