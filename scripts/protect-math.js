'use strict';

/**
 * Protect LaTeX math expressions ($$...$$ and $...$) from hexo-renderer-marked
 * so Markdown emphasis (_), escaped braces (\{ \}), and line breaks (\\) are
 * preserved intact for client-side MathJax rendering.
 */

const TOKEN_PREFIX = 'HEXOMATHTOKEN';
const TOKEN_SUFFIX = 'END';
const TOKEN_RE = /HEXOMATHTOKEN(\d+)END/g;

function escapeHtmlForMathJax(tex) {
  return tex
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function isEscaped(str, idx) {
  let backslashes = 0;
  for (let i = idx - 1; i >= 0 && str[i] === '\\'; i--) {
    backslashes++;
  }
  return backslashes % 2 === 1;
}

function protectMath(content) {
  const tokens = [];
  let out = '';
  let i = 0;
  const n = content.length;

  while (i < n) {
    // 1. Preserve {% raw %} ... {% endraw %} untouched
    if (content.startsWith('{%', i)) {
      const rawOpen = content.slice(i).match(/^\{%\s*raw\s*%\}/);
      if (rawOpen) {
        const endMatch = content.slice(i + rawOpen[0].length).match(/\{%\s*endraw\s*%\}/);
        if (endMatch) {
          const endIdx = i + rawOpen[0].length + endMatch.index + endMatch[0].length;
          out += content.slice(i, endIdx);
          i = endIdx;
          continue;
        }
      }
    }

    // 2. Preserve fenced code blocks (``` or ~~~) at line start
    if (i === 0 || content[i - 1] === '\n') {
      const fenceMatch = content.slice(i).match(/^[ \t]{0,3}(`{3,}|~{3,})/);
      if (fenceMatch) {
        const fenceChar = fenceMatch[1][0];
        const fenceLen = fenceMatch[1].length;
        const lineEnd = content.indexOf('\n', i);
        if (lineEnd === -1) {
          out += content.slice(i);
          break;
        }
        const closeRe = new RegExp(`^[ \\t]{0,3}${fenceChar}{${fenceLen},}[ \\t]*$`, 'm');
        const rest = content.slice(lineEnd + 1);
        const closeMatch = rest.match(closeRe);
        if (closeMatch) {
          const closeLineEnd = rest.indexOf('\n', closeMatch.index);
          const endIdx = closeLineEnd === -1 ? n : lineEnd + 1 + closeLineEnd + 1;
          out += content.slice(i, endIdx);
          i = endIdx;
          continue;
        } else {
          out += content.slice(i);
          break;
        }
      }
    }

    // 3. Preserve inline code spans (`...`)
    if (content[i] === '`' && !isEscaped(content, i)) {
      let ticks = 1;
      while (i + ticks < n && content[i + ticks] === '`') ticks++;
      const delim = '`'.repeat(ticks);
      const closeIdx = content.indexOf(delim, i + ticks);
      if (closeIdx !== -1) {
        out += content.slice(i, closeIdx + ticks);
        i = closeIdx + ticks;
        continue;
      }
    }

    // 4. Display math: $$...$$
    if (content[i] === '$' && content[i + 1] === '$' && !isEscaped(content, i)) {
      let j = i + 2;
      let found = -1;
      while (j < n - 1) {
        if (content[j] === '$' && content[j + 1] === '$' && !isEscaped(content, j)) {
          found = j;
          break;
        }
        j++;
      }
      if (found !== -1 && found > i + 2) {
        const tex = content.slice(i, found + 2);
        const id = tokens.length;
        tokens.push(escapeHtmlForMathJax(tex));
        out += `${TOKEN_PREFIX}${id}${TOKEN_SUFFIX}`;
        i = found + 2;
        continue;
      }
    }

    // 5. Inline math: $...$ (single line, non-empty, Pandoc-style boundary checks)
    if (
      content[i] === '$' &&
      content[i + 1] !== '$' &&
      !isEscaped(content, i) &&
      i + 1 < n &&
      !/\s/.test(content[i + 1])
    ) {
      let j = i + 1;
      let found = -1;
      while (j < n && content[j] !== '\n') {
        if (
          content[j] === '$' &&
          !isEscaped(content, j) &&
          !/\s/.test(content[j - 1]) &&
          (j + 1 >= n || !/[0-9]/.test(content[j + 1]))
        ) {
          found = j;
          break;
        }
        j++;
      }
      if (found !== -1) {
        const tex = content.slice(i, found + 1);
        const id = tokens.length;
        tokens.push(escapeHtmlForMathJax(tex));
        out += `${TOKEN_PREFIX}${id}${TOKEN_SUFFIX}`;
        i = found + 1;
        continue;
      }
    }

    out += content[i];
    i++;
  }

  return { content: out, tokens };
}

function restoreMath(text, tokens) {
  if (!text || !tokens || !tokens.length) return text;
  return text.replace(TOKEN_RE, (_, idx) => {
    const val = tokens[Number(idx)];
    return val !== undefined ? val : _;
  });
}

hexo.extend.filter.register('before_post_render', function (data) {
  if (!data || typeof data.content !== 'string') return data;
  if (!data.content.includes('$')) return data;
  const result = protectMath(data.content);
  data.content = result.content;
  data._protectedMathTokens = result.tokens;
  return data;
}, 5);

hexo.extend.filter.register('after_post_render', function (data) {
  if (!data || !data._protectedMathTokens || !data._protectedMathTokens.length) return data;
  const tokens = data._protectedMathTokens;
  data.content = restoreMath(data.content, tokens);
  if (typeof data.excerpt === 'string') {
    data.excerpt = restoreMath(data.excerpt, tokens);
  }
  if (typeof data.more === 'string') {
    data.more = restoreMath(data.more, tokens);
  }
  delete data._protectedMathTokens;
  return data;
}, 5);
