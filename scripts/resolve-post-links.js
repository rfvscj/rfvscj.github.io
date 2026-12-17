'use strict';

const path = require('path');

/**
 * Resolves Obsidian / relative Markdown post links (e.g. `[Title](CUDA教程-2-内存模型与优化)`
 * or `[Title](../算子与GPU体系/CUDA教程-2-内存模型与优化.md)`) to real Hexo `:hash.html`
 * permalinks during HTML rendering, so cross-post links work in both Obsidian and Hexo.
 */
hexo.extend.filter.register('after_post_render', function(data) {
  if (!data || !data.content) return data;

  const Post = hexo.model('Post');
  const urlFor = hexo.extend.helper.get('url_for').bind(hexo);
  const posts = Post.toArray();
  if (!posts.length) return data;

  const byBasename = new Map();
  const byRelPath = new Map();

  for (const post of posts) {
    if (post.published === false) continue;
    const relNoExt = post.source.replace(/^_posts\//, '').replace(/\.md$/i, '');
    const base = path.posix.basename(relNoExt);
    const targetUrl = urlFor(post.path);
    byRelPath.set(relNoExt, targetUrl);
    if (!byBasename.has(base)) {
      byBasename.set(base, targetUrl);
    }
  }

  data.content = data.content.replace(/href="([^"#?]+)(#[^"]*)?"/g, (match, rawHref, hashPart = '') => {
    if (/^(?:https?:|mailto:|tel:|javascript:|\/)/i.test(rawHref)) {
      return match;
    }

    let decoded;
    try {
      decoded = decodeURIComponent(rawHref);
    } catch (_) {
      decoded = rawHref;
    }

    const cleaned = decoded
      .replace(/^(?:\.\/|\.\.\/)+/, '')
      .replace(/\.md$/i, '');

    if (byRelPath.has(cleaned)) {
      return `href="${byRelPath.get(cleaned)}${hashPart}"`;
    }

    const base = path.posix.basename(cleaned);
    if (byBasename.has(base)) {
      return `href="${byBasename.get(base)}${hashPart}"`;
    }

    return match;
  });

  return data;
});
