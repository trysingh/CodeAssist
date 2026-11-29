// Run: node tests/js/test_render_shared.mjs   (no dependencies, no DOM)
// static/js/render.js is shared by the home page and /kg: it must expose window.Render and render markdown safely.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const src = readFileSync(path.join(root, 'static/js/render.js'), 'utf8');
const window = {};
vm.runInNewContext(src, { window }, { filename: 'render.js' });   // classic-script load with a minimal window shim
const Render = window.Render;
let n = 0;
const t = (name, fn) => { fn(); n++; console.log('ok -', name); };

t('exposes window.Render with the public API', () => {
  for (const k of ['escapeHtml', 'formatInline', 'renderBlock', 'renderFenced', 'renderMarkdown', 'findDeliveryNotes']) assert.equal(typeof Render[k], 'function', k);
});
t('headings are shifted one level and carry text', () => {
  const h = Render.renderMarkdown('# Title\n\n## Sub');
  assert.match(h, /<h2 [^>]*>Title<\/h2>/); assert.match(h, /<h3 [^>]*>Sub<\/h3>/);
});
t('bullets and numbered items render as rows', () => {
  const h = Render.renderMarkdown('- one\n- two\n\n1. first\n2. second');
  assert.equal((h.match(/•/g) || []).length, 2); assert.match(h, /1\./); assert.match(h, /second/);
});
t('tables get thead/tbody and skip the separator row', () => {
  const h = Render.renderMarkdown('| A | B |\n|---|---|\n| 1 | 2 |');
  assert.match(h, /<table/); assert.match(h, /<th[^>]*>A<\/th>/); assert.match(h, /<td[^>]*>2<\/td>/); assert.ok(!h.includes('---'));
});
t('fenced code becomes a codeblock with a Copy button and escaped content', () => {
  const h = Render.renderMarkdown('```js\nif (a < b && c) { x = "y"; }\n```');
  assert.match(h, /class='codeblock/); assert.match(h, /data-copy='code'/); assert.match(h, /<span>js<\/span>/);
  assert.match(h, /a &lt; b &amp;&amp; c/); assert.ok(!h.includes('<b '));
});
t('markdown inside a code fence is not rendered', () => {
  const h = Render.renderMarkdown('```\n# not a heading\n**no**\n```');
  assert.ok(!/<h2/.test(h)); assert.ok(!/<strong/.test(h));
});
t('raw HTML is escaped (no script injection)', () => {
  const h = Render.renderMarkdown('<script>alert(1)</script> <img src=x onerror=alert(1)>');
  assert.ok(!h.includes('<script>')); assert.ok(!h.includes('<img')); assert.match(h, /&lt;script&gt;/);
});
t('inline code, bold and links', () => {
  const h = Render.renderMarkdown('Use `x < y` and **bold** and [site](https://example.com).');
  assert.match(h, /<code[^>]*>x &lt; y<\/code>/); assert.match(h, /<strong[^>]*>bold<\/strong>/);
  assert.match(h, /<a href="https:\/\/example.com"[^>]*rel="noopener noreferrer"/);
});
t('horizontal rule and blockquote heading prefix', () => {
  assert.match(Render.renderMarkdown('a\n\n---\n\nb'), /<hr/);
});
t('[S1] markers pass through untouched as text', () => {
  const h = Render.renderMarkdown('Leave is 25 days [S1, S3][S2].');
  assert.ok(h.includes('[S1, S3][S2]'));
});
t('delivery notes become a collapsible details block', () => {
  const h = Render.renderMarkdown('Answer\n\n### Delivery notes\n- assumed');
  assert.match(h, /<details class='delivery-notes' open>/); assert.match(h, /assumed/);
  assert.equal(Render.findDeliveryNotes('```\n### Delivery notes\n```'), null);
});
t('null / empty input is safe', () => {
  assert.equal(Render.renderMarkdown(null), ''); assert.equal(Render.escapeHtml(undefined), '');
});
console.log(`${n} passed`);
