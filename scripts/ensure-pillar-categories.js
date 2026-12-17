'use strict';

/**
 * Ensures all 5 core AI Infra pillar category pages exist even before a pillar
 * gets its first published post, preventing broken links from /start/ or /about/.
 * Once a pillar has >= 1 published post, hexo-generator-category generates it natively.
 */
const PILLAR_CATEGORIES = [
  '推理调度与引擎',
  '算子与GPU体系',
  '分布式与集群系统',
  '模型架构与演进',
  '工程效能与思考',
];

hexo.extend.generator.register('ai-infra-empty-pillars', function(locals) {
  const catDir = (this.config.category_dir || 'categories').replace(/^\/+|\/+$/g, '');
  const activeNames = new Set(
    locals.categories
      .filter(cat => cat.length > 0)
      .map(cat => cat.name)
  );

  const emptyPosts = {
    data: [],
    length: 0,
    each() {},
    forEach() {},
    toArray() { return []; },
  };

  return PILLAR_CATEGORIES
    .filter(name => !activeNames.has(name))
    .map(name => ({
      path: `${catDir}/${name}/index.html`,
      data: {
        category: name,
        posts: emptyPosts,
        total: 1,
        current: 1,
        prev: 0,
        next: 0,
      },
      layout: ['category', 'archive', 'index'],
    }));
});
