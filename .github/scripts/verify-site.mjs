import fs from 'node:fs';
import path from 'node:path';

const PILLARS = [
  '推理调度与引擎',
  '算子与GPU体系',
  '分布式与集群系统',
  '模型架构与演进',
  '工程效能与思考',
];

const SKILL_MIRRORS = [
  '.codex/skills/blog-manager',
  '.agents/skills/blog-manager',
  '.claude/skills/blog-manager',
];

const STATIC_ONLY = process.argv.includes('--static-only');
const ROOT = process.cwd();
const POSTS_DIR = path.join(ROOT, 'source', '_posts');
const PUBLIC_DIR = path.join(ROOT, 'public');

const errors = [];

function walkFiles(dir, baseDir = dir) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(fullPath, baseDir));
    } else if (entry.isFile()) {
      const rel = path.relative(baseDir, fullPath).split(path.sep).join('/');
      results.push({ fullPath, rel });
    }
  }
  return results;
}

function unquoteYaml(value) {
  const trimmed = value.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    return trimmed.slice(1, -1).trim();
  }
  return trimmed;
}

function parseCategories(frontMatter) {
  const lines = frontMatter.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const match = lines[i].match(/^categories:\s*(.*)$/);
    if (!match) continue;
    const inline = match[1].trim();
    if (inline) {
      if (inline.startsWith('[') && inline.endsWith(']')) {
        return inline
          .slice(1, -1)
          .split(',')
          .map(unquoteYaml)
          .filter(Boolean);
      }
      return [unquoteYaml(inline)].filter(Boolean);
    }
    const items = [];
    for (let j = i + 1; j < lines.length; j++) {
      const line = lines[j];
      if (!line.trim()) continue;
      const itemMatch = line.match(/^\s+-\s+(.+)$/);
      if (itemMatch) {
        items.push(unquoteYaml(itemMatch[1]));
      } else {
        break;
      }
    }
    return items;
  }
  return [];
}

// Check 1: Published post front matter & pillar folder alignment
function checkPosts() {
  if (!fs.existsSync(POSTS_DIR)) {
    errors.push('Missing directory: source/_posts');
    return 0;
  }

  const pillarSet = new Set(PILLARS);
  const mdFiles = walkFiles(POSTS_DIR).filter((f) => f.rel.endsWith('.md'));
  let publishedCount = 0;

  for (const { fullPath, rel } of mdFiles) {
    const content = fs.readFileSync(fullPath, 'utf8');
    const fmMatch = content.match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/);
    if (!fmMatch) {
      errors.push(`Post missing valid front matter: source/_posts/${rel}`);
      continue;
    }
    const fm = fmMatch[1];
    if (/^published:\s*false\b/m.test(fm)) {
      continue;
    }

    publishedCount++;
    const segments = rel.split('/');
    const topFolder = segments.length > 1 ? segments[0] : '';
    if (!pillarSet.has(topFolder)) {
      errors.push(
        `Published post is not under a valid pillar folder (${PILLARS.join(', ')}): source/_posts/${rel}`
      );
      continue;
    }

    const categories = parseCategories(fm);
    if (categories.length !== 1 || categories[0] !== topFolder) {
      errors.push(
        `Published post categories mismatch: source/_posts/${rel} has categories=${JSON.stringify(categories)}, expected ["${topFolder}"]`
      );
    }
  }

  return publishedCount;
}

// Check 2: 3-way blog-manager skill mirror sync
function checkSkillMirrors() {
  const [baseMirror, ...otherMirrors] = SKILL_MIRRORS;
  const baseDir = path.join(ROOT, baseMirror);
  if (!fs.existsSync(baseDir)) {
    errors.push(`Missing skill mirror directory: ${baseMirror}`);
    return;
  }

  const baseFiles = walkFiles(baseDir);
  const baseMap = new Map(baseFiles.map((f) => [f.rel, fs.readFileSync(f.fullPath)]));

  for (const mirror of otherMirrors) {
    const mirrorDir = path.join(ROOT, mirror);
    if (!fs.existsSync(mirrorDir)) {
      errors.push(`Missing skill mirror directory: ${mirror}`);
      continue;
    }
    const mirrorFiles = walkFiles(mirrorDir);
    const mirrorMap = new Map(mirrorFiles.map((f) => [f.rel, fs.readFileSync(f.fullPath)]));

    for (const rel of baseMap.keys()) {
      if (!mirrorMap.has(rel)) {
        errors.push(`Skill mirror ${mirror} is missing file: ${rel}`);
      } else if (!baseMap.get(rel).equals(mirrorMap.get(rel))) {
        errors.push(`Skill mirror ${mirror} differs from ${baseMirror}: ${rel}`);
      }
    }
    for (const rel of mirrorMap.keys()) {
      if (!baseMap.has(rel)) {
        errors.push(`Skill mirror ${mirror} has extra file not in ${baseMirror}: ${rel}`);
      }
    }
  }
}

// Check 3: Required generated files & 5 pillar category pages
function checkRequiredArtifacts() {
  if (!fs.existsSync(PUBLIC_DIR)) {
    errors.push('Missing generated directory: public/');
    return false;
  }

  const requiredFiles = [
    { rel: 'index.html' },
    { rel: 'sitemap.xml', mustContain: '<urlset' },
    { rel: 'baidusitemap.xml', mustContain: '<urlset' },
    ...PILLARS.map((p) => ({ rel: `categories/${p}/index.html` })),
  ];

  for (const req of requiredFiles) {
    const fullPath = path.join(PUBLIC_DIR, req.rel);
    if (!fs.existsSync(fullPath)) {
      errors.push(`Missing required generated file: public/${req.rel}`);
      continue;
    }
    const content = fs.readFileSync(fullPath, 'utf8');
    if (!content.trim()) {
      errors.push(`Generated file is empty: public/${req.rel}`);
    } else if (req.mustContain && !content.includes(req.mustContain)) {
      errors.push(`Generated file public/${req.rel} does not contain expected marker "${req.mustContain}"`);
    }
  }

  return true;
}

function routeExists(candidate, validRoutes) {
  const noTrail = candidate.length > 1 ? candidate.replace(/\/+$/, '') : candidate;
  const withTrail = noTrail === '/' ? '/' : `${noTrail}/`;
  const withIndex = noTrail === '/' ? '/index.html' : `${noTrail}/index.html`;
  return (
    validRoutes.has(candidate) ||
    validRoutes.has(noTrail) ||
    validRoutes.has(withTrail) ||
    validRoutes.has(withIndex)
  );
}

// Check 4: HTML math placeholder leaks & internal links/images
function checkGeneratedHtml() {
  const allPublicFiles = walkFiles(PUBLIC_DIR);
  const validRoutes = new Set(['/']);

  for (const { rel } of allPublicFiles) {
    const normalized = `/${rel}`;
    validRoutes.add(normalized);
    if (normalized.endsWith('/index.html')) {
      const dir = normalized.slice(0, -'index.html'.length);
      validRoutes.add(dir);
      if (dir.length > 1) {
        validRoutes.add(dir.slice(0, -1));
      }
    }
  }

  const htmlFiles = allPublicFiles.filter((f) => f.rel.endsWith('.html'));
  const attrRe = /\b(?:href|src)="([^"]+)"/g;
  const mathLeakRe = /HEXOMATHTOKEN\d+END/g;

  for (const { fullPath, rel } of htmlFiles) {
    const rawHtml = fs.readFileSync(fullPath, 'utf8');
    const leaks = rawHtml.match(mathLeakRe);
    if (leaks) {
      errors.push(`Math placeholder leak in public/${rel}: ${leaks.slice(0, 3).join(', ')}`);
    }

    // Fluid's stock hidden demo links page references /img/favicon.png with onerror_avatar fallback.
    if (rel === 'links/index.html') {
      continue;
    }

    const stripped = rawHtml
      .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '')
      .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, '');

    const currentDir = path.posix.dirname(`/${rel}`);
    let match;
    attrRe.lastIndex = 0;
    while ((match = attrRe.exec(stripped)) !== null) {
      const original = match[1].trim();
      if (
        !original ||
        /^(?:https?:|\/\/|mailto:|tel:|javascript:|data:|#|\?)/i.test(original)
      ) {
        continue;
      }

      const clean = original.split('#')[0].split('?')[0].trim();
      if (!clean) continue;

      let decoded;
      try {
        decoded = decodeURIComponent(clean);
      } catch {
        errors.push(`Malformed percent-encoding in public/${rel}: ${original}`);
        continue;
      }

      const resolved = decoded.startsWith('/')
        ? path.posix.normalize(decoded)
        : path.posix.normalize(path.posix.join(currentDir, decoded));

      if (!routeExists(resolved, validRoutes)) {
        errors.push(`Broken internal reference in public/${rel}: ${original} (resolved: ${resolved})`);
      }
    }
  }

  return htmlFiles.length;
}

const publishedCount = checkPosts();
checkSkillMirrors();

let htmlCount = 0;
if (!STATIC_ONLY) {
  if (checkRequiredArtifacts()) {
    htmlCount = checkGeneratedHtml();
  }
}

if (errors.length > 0) {
  console.error(`Site verification FAILED with ${errors.length} error(s):`);
  for (const err of errors) {
    console.error(`- ${err}`);
  }
  process.exit(1);
}

if (STATIC_ONLY) {
  console.log(
    `Static verification PASSED: ${publishedCount} published post(s) aligned with pillar categories, ${SKILL_MIRRORS.length} skill mirrors in sync.`
  );
} else {
  console.log(
    `Site verification PASSED: ${publishedCount} published post(s), ${SKILL_MIRRORS.length} skill mirrors in sync, ${PILLARS.length} pillar pages & sitemaps valid, ${htmlCount} HTML file(s) checked with 0 math leaks or broken references.`
  );
}
