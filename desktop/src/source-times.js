/**
 * 随包源码的修改时间：打包时记下，安装后恢复。
 *
 * 安装版把字节码缓存写在数据根（layout.js 的 PYTHONPYCACHEPREFIX），按源码的绝对路径存放；
 * 解释器以源码修改时间的整秒与文件大小判断缓存是否有效。打包链保留每个文件的修改时间，
 * 安装程序解压时却把它们全部改成安装时刻，于是每次覆盖安装之后缓存全部失效，第一次启动要
 * 重新编译并写回约 3,500 个模块。打包时记下修改时间、安装后恢复，没改过的模块继续使用已有的
 * 缓存，只有真正改过的模块重新编译。
 *
 * 只记随包 Python 与后端源码中的 .py：插件目录中的代码由 harness 自己的 Python 运行，缓存在别处。
 */

import { readdirSync, statSync, writeFileSync } from 'node:fs'
import { readFile, stat, utimes } from 'node:fs/promises'
import { join, relative, sep } from 'node:path'

// 恢复时先看它：修改时间与清单一致，说明这次安装之后已经恢复过。它最后恢复，恢复中途被
// 打断时，下次启动从头再来。
const SENTINEL = 'backend/src/hivememory/_version.py'
// 相对 resources 目录（安装后）或 desktop/build（打包时），两者的布局相同。
const SOURCE_ROOTS = ['python', 'backend/src']
// 同时进行的设置数：异步进行，不阻塞主进程与启动页。
const CONCURRENCY = 32

/**
 * 记下 rootDir 下随包源码的修改时间，写成清单；返回记下的文件数。
 *
 * 清单中的路径相对 rootDir、以 / 分隔，时间是向下取整的毫秒：解释器比对整秒，向下取整不会
 * 改变整秒，四舍五入可能进到下一秒，那个文件的缓存就永远对不上。
 */
export function recordSourceTimes(rootDir, manifestPath) {
  const files = {}
  for (const sourceRoot of SOURCE_ROOTS) collectSources(rootDir, join(rootDir, sourceRoot), files)
  if (!(SENTINEL in files)) throw new Error(`随包的源码中没有 ${SENTINEL}`)
  writeFileSync(manifestPath, JSON.stringify({ sentinel: SENTINEL, files }))
  return Object.keys(files).length
}

function collectSources(rootDir, dir, files) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name)
    if (entry.isDirectory()) {
      collectSources(rootDir, path, files)
    } else if (entry.name.endsWith('.py')) {
      files[relative(rootDir, path).split(sep).join('/')] = Math.floor(statSync(path).mtimeMs)
    }
  }
}

/**
 * 把 rootDir 下随包源码的修改时间恢复成清单中的值。
 *
 * 哨兵文件已是清单中的时间时什么都不做，返回 `{ needed: false }`；否则返回
 * `{ needed: true, restored, failed, firstError }`。单个文件设置失败只计数，那个模块照常
 * 重新编译；读不到清单或哨兵时抛出。
 */
export async function restoreSourceTimes(rootDir, manifestPath) {
  const { sentinel, files } = JSON.parse(await readFile(manifestPath, 'utf8'))
  const sentinelPath = join(rootDir, sentinel)
  if (Math.floor((await stat(sentinelPath)).mtimeMs) === files[sentinel]) return { needed: false }

  const pending = Object.entries(files).filter(([path]) => path !== sentinel)
  const total = pending.length
  let failed = 0
  let firstError = null
  const worker = async () => {
    for (let item = pending.pop(); item; item = pending.pop()) {
      const [path, mtimeMs] = item
      const time = new Date(mtimeMs)
      try {
        await utimes(join(rootDir, path), time, time)
      } catch (error) {
        failed += 1
        firstError ??= error.code ?? error.message
      }
    }
  }
  await Promise.all(Array.from({ length: CONCURRENCY }, worker))
  const sentinelTime = new Date(files[sentinel])
  await utimes(sentinelPath, sentinelTime, sentinelTime)
  return { needed: true, restored: total + 1 - failed, failed, firstError }
}
