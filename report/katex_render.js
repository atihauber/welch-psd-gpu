#!/usr/bin/env node
// Renders the formulas pandoc leaves as TeX (<span class="math ...">\( ... \)</span>) to HTML with KaTeX
// and inlines KaTeX's stylesheet with its woff2 fonts as data URIs, so the page is self-contained
// (GitHub Pages) and WeasyPrint, which runs no JavaScript, can print it.
// Usage: node katex_render.js in.html [out.html]
// KaTeX location: KATEX_DIR (default ~/.cache/katex-build/node_modules/katex); install: see build.sh.
const fs = require('fs'), path = require('path'), os = require('os');
const dir = process.env.KATEX_DIR || path.join(os.homedir(), '.cache/katex-build/node_modules/katex');
const katex = require(path.join(dir, 'dist/katex.js'));
const [inp, out = inp] = process.argv.slice(2);
const unesc = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
let n = 0;
let html = fs.readFileSync(inp, 'utf8');
html = html.replace(/<span class="math (inline|display)">\\[(\[]([\s\S]*?)\\[)\]]<\/span>/g, (_, kind, tex) => {
  n++;
  return katex.renderToString(unesc(tex), { displayMode: kind === 'display', throwOnError: true, output: 'html' });
});
// inline the stylesheet; keep only the woff2 source of each font and embed it
let css = fs.readFileSync(path.join(dir, 'dist/katex.min.css'), 'utf8');
css = css.replace(/src:url\(fonts\/([^)]+\.woff2)\) format\("woff2"\)[^;}]*/g, (_, f) =>
  `src:url(data:font/woff2;base64,${fs.readFileSync(path.join(dir, 'dist/fonts', f)).toString('base64')}) format("woff2")`);
html = html.replace('</head>', `<style>${css}</style></head>`);
fs.writeFileSync(out, html);
console.error(`KaTeX: ${n} formulas`);
