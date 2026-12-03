import fs from 'node:fs';

export const rankingConfig = JSON.parse(fs.readFileSync(new URL('./config/ranking.json', import.meta.url), 'utf8'));
const presets = rankingConfig.presets;

export function rankingPolicy(priority = 'balanced', cap = 0) {
  if (!Object.hasOwn(presets, priority)) throw Error('请选择有效的排序偏好。');
  const p = presets[priority];
  return {
    priority,
    label: p.label,
    commuteMax: cap ? p.commute : rankingConfig.noBudgetCommute,
    rentMax: cap ? p.rent : 0,
    priceFirst: !!cap && priority === 'budget'
  };
}
// Linear interpolation avoids abrupt rank changes at a time or rent threshold.
function fraction(ratio, anchors) {
  for (let i = 1; i < anchors.length; i++) {
    const [x, y] = anchors[i], [prevX, prevY] = anchors[i - 1];
    if (ratio <= x) return prevY + (y - prevY) * (ratio - prevX) / (x - prevX);
  }
  return anchors.at(-1)[1];
}
const tenth = n => Math.round(n * 10) / 10;
const day = 86400000;
const shanghaiDay = ms => Math.floor((ms + 8 * 3600000) / day);
function calendarDay(y, m, d) {
  const ms = Date.UTC(y, m - 1, d), date = new Date(ms);
  return date.getUTCMonth() === m - 1 && date.getUTCDate() === d ? Math.floor(ms / day) : null;
}
export function listingDay(raw, seen) {
  const text = String(raw || '').trim();
  if (!text) return null;
  if (/^\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)$/.test(text)) {
    const ms = Date.parse(text);
    return Number.isFinite(ms) ? shanghaiDay(ms) : null;
  }
  const full = text.match(/(?:^|\D)(20\d\d)[年./-](\d{1,2})[月./-](\d{1,2})(?!\d)/);
  if (full) return calendarDay(+full[1], +full[2], +full[3]);
  const ms = Date.parse(seen);
  if (!Number.isFinite(ms)) return null;
  const observed = shanghaiDay(ms);
  const partial = text.match(/(?:^|\s)(\d{1,2})[-月](\d{1,2})(?!\d)/);
  if (partial) {
    const year = new Date(observed * day).getUTCFullYear();
    const date = calendarDay(year, +partial[1], +partial[2]);
    return date != null && date > observed ? calendarDay(year - 1, +partial[1], +partial[2]) : date;
  }
  if (/今天|刚刚|\d+\s*分钟前/.test(text)) return /分钟前/.test(text) ? shanghaiDay(ms - Number(text.match(/(\d+)\s*分钟前/)[1]) * 60000) : observed;
  if (/昨天/.test(text)) return observed - 1;
  const relative = text.match(/(\d+)\s*(天|小时)前/);
  return relative ? shanghaiDay(ms - Number(relative[1]) * (relative[2] === '天' ? day : 3600000)) : null;
}
export function scoreListing(post, lead, route, limit, cap, policy, now) {
  const info = rankingConfig.information;
  const rent = lead.rent?.max ?? null;
  const missingLimit = !(Number.isFinite(limit) && limit > 0);
  const scoringLimit = missingLimit ? rankingConfig.defaultCommuteLimitMinutes : limit;
  const parts = [];
  const add = (key, label, max, points, reason) => parts.push({ key, label, max, points: tenth(points), reason });
  add('commute', '通勤', policy.commuteMax, policy.commuteMax * fraction(route.minutes / scoringLimit, rankingConfig.commuteCurve),
    '单程约 ' + route.minutes + ' 分钟，' + (missingLimit ? '未填上限，按默认 ' + scoringLimit + ' 分钟折算' : '上限 ' + scoringLimit + ' 分钟'));
  if (cap) add('rent', '月租', policy.rentMax, policy.rentMax * fraction(rent / cap, rankingConfig.rentCurve),
    (lead.rent.min === rent ? '月租 ' : '区间上限 ') + rent + ' 元，预算 ' + cap + ' 元');
  const assumed = route.accessEvidence === 'stationOnly';
  const navigated = ['高德公交导航', '高德位置匹配'].includes(route.provider);
  add('route', '定位依据', info.route, navigated ? info.route : assumed ? 1 : 4,
    navigated ? '按房源地址导航' : assumed ? '原帖只提到站名，步行按默认值估算' : '有坐标、原帖到站距离或步行用时，路线含估算');
  add('quote', '报价依据', info.quote, rent == null ? 0 : lead.rent.min === rent ? info.quote : 2,
    rent == null ? '月租待确认' : lead.rent.min === rent ? '有明确单一月租' : '原文给出报价区间');
  const reply = lead.origin === '回复';
  const part = reply ? post.replies?.[lead.replyIndex] : post;
  const interior = !!part?.roomPhotos?.length || (!reply && post.replies?.some(r => r.authorProof && r.roomPhotos?.length));
  const gallery = post.source === 'wellcee' && !reply && post.photos?.length;
  add('photos', '房源配图', info.photos, interior ? info.interiorPhotos : gallery ? info.wellceeGallery : 0,
    interior ? '本条线索有识别出的室内图' : gallery ? '有房源相册，室内画面未分类' : '尚无可确认的室内图');
  const raw = reply ? lead.date : post.date, date = listingDay(raw, post.seen);
  const age = date == null ? null : shanghaiDay(now) - date;
  const valid = age != null && age >= 0;
  add('fresh', '信息时效', info.fresh, !valid ? 0 : age <= 7 ? rankingConfig.freshness.week : age <= 30 ? rankingConfig.freshness.month : age <= 60 ? rankingConfig.freshness.twoMonths : 0,
    valid ? '来源所标日期距今 ' + age + ' 天' : '来源日期待确认');
  const commute = parts[0].points;
  const total = tenth(parts.reduce((sum, p) => sum + p.points, 0));
  return {
    total,
    stars: Math.round(total / 10) / 2,
    commute,
    commuteMax: policy.commuteMax,
    rent: cap ? parts[1].points : null,
    rentMax: policy.rentMax,
    parts
  };
}
export function tieBreakRule(policy) {
  if (!policy.rentMax) return '通勤时间 → 固定房源编号';
  return policy.priceFirst ? '月租 → 通勤时间 → 固定房源编号' : '通勤时间 → 月租 → 固定房源编号';
}
export function rankMatches(matches, policy) {
  matches.sort((a, b) => {
    const time = a.route.minutes - b.route.minutes;
    const rent = policy.rentMax ? a.rent - b.rent : 0;
    return b.score.total - a.score.total || (policy.priceFirst ? rent : time) || (policy.priceFirst ? time : rent) || a.key.localeCompare(b.key, 'en');
  });
  const rule = tieBreakRule(policy);
  matches.forEach((m, i) => {
    m.rank = i + 1;
    m.tieBreak = {
      rule,
      commute: m.route?.minutes ?? null,
      rent: m.rent ?? null,
      key: m.key
    };
  });
}
