import snapshot from './feed.json' with { type: 'json' };

// Only these editorial indexes may initiate network requests.
const indexes = [
  { name: '游民星空 · 攻略专题', url: 'https://www.gamersky.com/handbook/Special/gta6/', kind: 'guides' },
  { name: '游民星空 · 新闻专题', url: 'https://www.gamersky.com/z/gta6/news/', kind: 'news' }
];
const cacheLifetime = 5 * 60 * 1000;
let activeRefresh;
let nextRefresh = 0;
let previous = snapshot;

function plainText(html) {
  const named = { amp: '&', quot: '"', apos: "'", lt: '<', gt: '>', nbsp: ' ' };
  return html.replace(/<[^>]*>/g, '').replace(/&(#x[\da-f]+|#\d+|[a-z]+);/gi, (original, key) => {
    if (key[0] !== '#') return named[key.toLowerCase()] ?? original;
    const hex = key[1].toLowerCase() === 'x';
    const code = parseInt(key.slice(hex ? 2 : 1), hex ? 16 : 10);
    return code <= 0x10ffff && code >= 32 ? String.fromCodePoint(code) : '';
  }).replace(/\s+/g, ' ').replace(/^\[(攻略|资讯)\]\s*/, '').trim();
}

function readItems(html, index, category, dated) {
  const result = [];
  const seen = new Set();
  const path = index.kind === 'news' ? 'news' : 'handbook';
  const article = new RegExp('^/' + path + '/\\d{6}/\\d+\\.shtml$');
  for (const match of html.matchAll(/<li\b[^>]*>([\s\S]*?)<\/li>/gi)) {
    const row = match[1];
    const link = row.match(/<a\b([^>]*?)>([\s\S]*?)<\/a\s*>/i);
    if (!link) continue;
    const href = link[1].match(/\bhref\s*=\s*["']([^"']+)["']/i)?.[1];
    if (!href) continue;
    let address;
    try { address = new URL(href, index.url); } catch { continue; }
    if (address.hostname !== 'www.gamersky.com' || !article.test(address.pathname)) continue;
    const url = 'https://www.gamersky.com' + address.pathname;
    if (seen.has(url)) continue;
    const date = row.match(/class=["']time["'][^>]*>\s*(\d{4}-\d{2}-\d{2})/i)?.[1];
    if (dated && !date) continue;
    const title = plainText(link[2]);
    if (!title) continue;
    seen.add(url);
    result.push({ title, url, source: '游民星空', category, ...(date ? { date } : {}) });
    if (result.length === 24) break;
  }
  return result;
}

async function loadIndex(index) {
  const response = await fetch(index.url, {
    headers: { Accept: 'text/html,application/xhtml+xml' },
    signal: AbortSignal.timeout(8500)
  });
  if (!response.ok) throw new Error('Source HTTP ' + response.status);
  const html = await response.text();
  const latest = html.indexOf('>最近更新<');
  if (latest < 0) throw new Error('Missing source section');
  const latestItems = readItems(html.slice(latest), index, index.kind === 'guides' ? '最新攻略' : '游戏资讯', true);
  if (!latestItems.length) throw new Error('Missing article list');
  if (index.kind === 'news') return latestItems;
  const recommendation = html.indexOf('>精品攻略推荐<');
  if (recommendation < 0 || recommendation >= latest) throw new Error('Missing recommendations');
  const featured = readItems(html.slice(recommendation, latest), index, '热门攻略', false);
  if (!featured.length) throw new Error('Missing featured titles');
  // The feature list uses the source editor's ordering, never fabricated view counts.
  const dates = new Map(latestItems.map(item => [item.url, item.date]));
  return [
    ...featured.map(item => dates.has(item.url) ? { ...item, date: dates.get(item.url) } : item),
    ...latestItems
  ];
}

async function refresh() {
  const results = await Promise.allSettled(indexes.map(loadIndex));
  const now = new Date().toISOString();
  const old = previous;
  const items = [];
  const sources = indexes.map((index, pos) => {
    const result = results[pos];
    const ok = result.status === 'fulfilled';
    const last = old.sources.find(source => source.url === index.url);
    const matching = old.items.filter(item => index.kind === 'news' ? item.category === '游戏资讯' : item.category !== '游戏资讯');
    items.push(...(ok ? result.value : matching));
    return { name: index.name, url: index.url, ok, fetchedAt: ok ? now : last?.fetchedAt ?? old.fetchedAt };
  });
  const hasLive = sources.some(source => source.ok);
  const allLive = sources.every(source => source.ok);
  const byUrl = new Map();
  for (const item of items) {
    const found = byUrl.get(item.url);
    if (!found) byUrl.set(item.url, { ...item, categories: item.categories?.slice() ?? [item.category] });
    else if (!found.categories.includes(item.category)) found.categories.push(item.category);
  }
  previous = {
    items: [...byUrl.values()], sources, fetchedAt: hasLive ? now : old.fetchedAt,
    status: hasLive ? 'live' : old.status === 'snapshot' ? 'snapshot' : 'cached',
    partial: hasLive && !allLive
  };
  nextRefresh = Date.now() + (allLive ? cacheLifetime : 30_000);
  return previous;
}

export async function getFeed() {
  if (Date.now() < nextRefresh) {
    return previous.status === 'snapshot' ? previous : { ...previous, status: 'cached' };
  }
  // Share one upstream refresh across concurrent requests.
  if (!activeRefresh) activeRefresh = refresh().finally(() => { activeRefresh = undefined; });
  return activeRefresh;
}
