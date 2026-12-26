// usage: node shoot.mjs <base> <outdir> <name=path>...   Pictures at 1440 and 390, light and dark, plus basic checks.
import { chromium } from 'playwright-core'
import { mkdirSync } from 'node:fs'
const [base, out, ...pages] = process.argv.slice(2)
mkdirSync(out, { recursive: true })
const modes = (process.env.MODES || 'light,dark').split(',')
const b = await chromium.launch({ channel: 'chrome' })
let bad = 0
for (const spec of pages) {
  const i = spec.indexOf('='); const name = spec.slice(0, i), path = spec.slice(i + 1)
  for (const mode of modes) for (const [size, w, h] of [['desktop', 1440, 900], ['phone', 390, 844]]) {
    const ctx = await b.newContext({ viewport: { width: w, height: h }, colorScheme: mode, deviceScaleFactor: size === 'phone' ? 2 : 1, extraHTTPHeaders: process.env.TOKEN ? { authorization: `Bearer ${process.env.TOKEN}` } : {} })
    const p = await ctx.newPage()
    const errs = []
    p.on('pageerror', e => errs.push('pageerror ' + e.message)); p.on('console', m => m.type() === 'error' && errs.push('console ' + m.text()))
    await p.goto(base + path, { waitUntil: 'load' })
    await p.waitForTimeout(Number(process.env.WAIT || 1500))
    const over = await p.evaluate(() => {
      const W = document.documentElement.clientWidth
      const wide = document.documentElement.scrollWidth - W
      const who = wide > 0 ? [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().right > W + 1).slice(0, 5).map(e => e.tagName + '.' + e.className) : []
      const fonts = [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family)
      return { wide, who, fonts: [...new Set(fonts)], h: document.documentElement.scrollHeight }
    })
    if (process.env.AXE && size === 'desktop') {
      await p.addScriptTag({ path: 'node_modules/axe-core/axe.min.js' })
      const v = await p.evaluate(async () => (await axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21aa', 'best-practice'] })).violations.map(v => `${v.id} x${v.nodes.length}: ${v.nodes.slice(0, 3).map(n => n.target.join(' ') + ' ' + (n.any[0]?.message || '')).join(' | ')}`))
      console.log(`AXE ${name} ${mode}: ${v.length ? '\n  ' + v.join('\n  ') : 'clean'}`)
    }
    console.log(`PAGE ${name} ${mode} ${size}: over=${over.wide} ${over.who.join(',')} h=${over.h} fonts=${over.fonts.join('/')} errors=${errs.length ? errs.join(' ; ') : 0}`)
    if (over.wide > 0 || errs.length) bad++
    const maxH = Number(process.env.MAXH) || (size === 'desktop' ? 2600 : 2400)
    await p.screenshot({ path: `${out}/${name}-${mode}-${size}.jpg`, type: 'jpeg', quality: 62, fullPage: true, clip: { x: 0, y: 0, width: w, height: Math.min(over.h, maxH) } })
    if (process.env.DUMP && mode === modes[0] && size === 'desktop') console.log('DOM-BEGIN ' + name + '\n' + (await p.evaluate(() => document.body.innerHTML)) + '\nDOM-END')
    await ctx.close()
  }
}
await b.close()
console.log('BAD ' + bad)
