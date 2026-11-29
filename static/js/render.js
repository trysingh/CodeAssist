/* Shared markdown renderer (home page + /kg). Emits Tailwind utility classes on the home page; /kg styles the same markup in its own CSS.
   Exposes window.Render (and module.exports under node). Load BEFORE app.js. */
(function (root) {
  const Render = {
      escapeHtml: function (s) {
          return String(s == null ? "" : s)
              .replace(/&/g, "&amp;")
              .replace(/</g, "&lt;")
              .replace(/>/g, "&gt;")
              .replace(/"/g, "&quot;")
              .replace(/'/g, "&#39;");
      },
      formatInline: function (s) {
          let cleaned = s
              .replace(/\$?\\rightarrow\$?/g, "→")
              .replace(/\$?\\leftarrow\$?/g, "←")
              .replace(/\$?\\Rightarrow\$?/g, "⇒");
          return cleaned
              // 1. Markdown Links [text](url)
              .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" class="text-blue-400 hover:underline inline-flex items-center gap-1" target="_blank" rel="noopener noreferrer">$1</a>')
              .replace(/`([^`\n]+)`/g, "<code class='bg-slate-100 text-emerald-700 dark:bg-slate-950 dark:text-emerald-300 px-1.5 py-0.5 rounded font-mono text-xs border border-slate-300 dark:border-slate-800'>$1</code>")
              .replace(/\*\*\*([^*\n]+)\*\*\*/g, "<strong class='text-slate-900 dark:text-white font-semibold'><em>$1</em></strong>")
              .replace(/\*\*([^*\n]+)\*\*/g, "<strong class='text-slate-900 dark:text-white font-semibold'>$1</strong>")
              .replace(/__([^_\n]+)__/g, "<strong class='text-slate-900 dark:text-white font-semibold'>$1</strong>")
              .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,!?:;)]|$)/g, "$1<em>$2</em>");
      },
      renderBlock: function (raw) {
          let normalized = String(raw == null ? "" : raw)
              .replace(/\r\n/g, "\n")
              .replace(/([^\n])\s+(#{1,6}\s+)/g, "$1\n$2")
              .replace(/([.:;!?])\s+(\*\s+\*\*)/g, "$1\n$2")
              .replace(/^\n+|\n+$/g, "");      // no spacer at the edges of a block next to a code fence

          return this._renderLines(this.escapeHtml(normalized).split("\n"), 0);
      },
      // Lines are already HTML-escaped. depth limits blockquote nesting to one level inside another.
      _renderLines: function (lines, depth) {
          const out = [];
          const SPACER = "<div class='h-2'></div>";
          const BLOCK_START = /^\s*(\||&gt;|#{1,6}\s|[-*]\s|\d+\.\s|([-*_]){3,}\s*$)/;
          const LI = /^([ \t]*)([-*]|\d+\.)\s+(.*)$/;
          let inTable = false;

          for (let i = 0; i < lines.length; i++) {
              let line = lines[i];

              if (/^\s*\|.*\|\s*$/.test(line)) {
                  if (/^\s*\|[\s\-:|]+\|\s*$/.test(line)) continue;
                  const cells = line.trim().slice(1, -1).split("|").map(c => this.formatInline(c.trim()));
                  if (!inTable) {
                      out.push("<div class='overflow-x-auto'><table class='w-full text-left border-collapse my-3 text-xs border border-slate-300 dark:border-slate-700'><thead><tr class='bg-slate-100 dark:bg-slate-900 border-b border-slate-300 dark:border-slate-700'>" + cells.map(c => "<th class='p-2 font-semibold text-slate-700 dark:text-slate-200'>" + c + "</th>").join("") + "</tr></thead><tbody>");
                      inTable = true;
                  } else {
                      out.push("<tr class='border-b border-slate-200 dark:border-slate-800'>" + cells.map(c => "<td class='p-2 text-slate-600 dark:text-slate-300'>" + c + "</td>").join("") + "</tr>");
                  }
                  continue;
              } else if (inTable) {
                  out.push("</tbody></table></div>");
                  inTable = false;
              }

              if (!line.trim()) {                       // blank line: one small spacer, never stacked
                  if (out.length && out[out.length - 1] !== SPACER) out.push(SPACER);
                  continue;
              }

              const h = line.match(/^(&gt;\s*)?(#{1,6})\s+(.*)$/);
              if (h) {
                  const lvl = Math.min(h[2].length + 1, 6);
                  out.push(`<h${lvl} class="font-bold text-slate-900 dark:text-white mt-4 mb-1.5 text-base">${this.formatInline(h[3])}</h${lvl}>`);
                  continue;
              }

              if (/^\s*([-*_]){3,}\s*$/.test(line)) {
                  out.push("<hr class='border-slate-300 dark:border-slate-700 my-3'>");
                  continue;
              }

              if (/^\s*&gt;/.test(line)) {              // blockquote: consecutive '> ' lines; one nested level ('> > ')
                  const inner = [];
                  let j = i;
                  while (j < lines.length && /^\s*&gt;/.test(lines[j])) { inner.push(lines[j].replace(/^\s*&gt;[ \t]?/, "")); j++; }
                  const body = depth < 1 ? this._renderLines(inner, depth + 1) : inner.map(l => this.formatInline(l)).join("<br>");
                  out.push("<blockquote class='border-l-4 border-slate-300 dark:border-slate-600 pl-3 my-2 text-slate-600 dark:text-slate-300'>" + body + "</blockquote>");
                  i = j - 1;
                  continue;
              }

              const li = line.match(LI);
              if (li) {
                  const run = [];
                  let j = i;
                  for (; j < lines.length; j++) {
                      const m = lines[j].match(LI);
                      if (!m) break;
                      const ind = m[1].replace(/\t/g, "    ").length;
                      run.push({ indent: ind >= 2 ? ind : 0, ordered: /\d/.test(m[2]), num: m[2], text: m[3] });
                  }
                  i = j - 1;
                  if (run.some(r => r.indent > 0)) { out.push(this._renderNestedList(run)); continue; }
                  for (const r of run) {
                      if (!r.ordered) out.push(`<div class="flex items-start space-x-2 my-1.5 pl-2"><span class="text-blue-400 font-bold">\u2022</span><div class="flex-1 min-w-0">${this.formatInline(r.text)}</div></div>`);
                      else out.push(`<div class="flex items-start space-x-2 my-1.5 pl-2"><span class="text-blue-400 font-mono text-xs font-bold">${r.num}</span><div class="flex-1 min-w-0">${this.formatInline(r.text)}</div></div>`);
                  }
                  continue;
              }

              const next = lines[i + 1];                // soft line break only when another plain text line follows
              const softBreak = next !== undefined && next.trim() !== "" && !BLOCK_START.test(next);
              out.push(this.formatInline(line) + (softBreak ? "<br>" : ""));
          }
          if (inTable) out.push("</tbody></table></div>");
          return out.join("");
      },
      // A list block with indentation: nested <ul>/<ol> (indent of 2+ spaces or a tab opens a level; ordered and bullet items may be mixed).
      _renderNestedList: function (items) {
          let html = "";
          const stack = [];
          const open = (it) => {
              const tag = it.ordered ? "ol" : "ul";
              stack.push({ indent: it.indent, tag });
              html += it.ordered ? `<ol class='list-decimal pl-6 my-1'${parseInt(it.num, 10) !== 1 ? ` start='${parseInt(it.num, 10)}'` : ""}>` : "<ul class='list-disc pl-6 my-1'>";
          };
          for (const it of items) {
              const tag = it.ordered ? "ol" : "ul";
              while (stack.length && it.indent < stack[stack.length - 1].indent) html += "</li></" + stack.pop().tag + ">";
              const top = stack[stack.length - 1];
              if (!top) open(it);
              else if (it.indent > top.indent) open(it);
              else if (top.tag === tag) html += "</li>";
              else { html += "</li></" + stack.pop().tag + ">"; open(it); }
              html += "<li>" + this.formatInline(it.text);
          }
          while (stack.length) html += "</li></" + stack.pop().tag + ">";
          return html;
      },
      // Answers end with "### Delivery notes" (assumptions / limitations / verified / unverified / requirements):
      // rendered as a collapsible callout card. A marker inside a code fence is not a heading.
      findDeliveryNotes: function (src) {
          const re = /^#{2,4}[ \t]*Delivery notes[ \t]*:?[ \t\r]*$/gim;
          let m;
          while ((m = re.exec(src))) {
              if ((src.slice(0, m.index).split("```").length - 1) % 2 === 0) return { index: m.index, length: m[0].length };
          }
          return null;
      },
      renderMarkdown: function (text) {
          const src = String(text == null ? "" : text);
          const dn = this.findDeliveryNotes(src);
          if (!dn) return this.renderFenced(src);
          const body = src.slice(dn.index + dn.length);
          return this.renderFenced(src.slice(0, dn.index)) +
              "<details class='delivery-notes' open><summary>Delivery notes</summary><div class='delivery-notes-body'>" +
              this.renderFenced(body) + "</div></details>";
      },
      renderFenced: function (text) {
          return String(text == null ? "" : text).split("```").map((part, i) => {
              if (i % 2 === 0) return this.renderBlock(part);
              const lang = (part.match(/^([^\n]*)\n/) || [, ""])[1].trim();
              const cleaned = part.replace(/^[^\n]*\n/, "").replace(/\n$/, "");
              return "<div class='codeblock my-3 rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-100 dark:bg-slate-950 overflow-hidden'>" +
                  "<div class='flex items-center justify-between px-3 py-1.5 bg-slate-200/80 dark:bg-slate-900/80 border-b border-slate-300 dark:border-slate-800 text-[11px] text-slate-600 dark:text-slate-400 font-mono'><span>" + this.escapeHtml(lang || "code") + "</span>" +
                  "<button type='button' data-copy='code' class='hover:text-slate-900 dark:hover:text-white'><span>Copy</span></button></div>" +
                  "<pre class='p-3.5 font-mono text-xs overflow-x-auto text-slate-800 dark:text-slate-200'><code>" + this.escapeHtml(cleaned) + "</code></pre></div>";
          }).join("");
      }
  };
  root.Render = Render;
  if (typeof module !== "undefined" && module.exports) module.exports = Render;
})(typeof window !== "undefined" ? window : globalThis);
