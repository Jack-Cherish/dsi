"""Export bounded search results from local yichen, bili and OpenCLI runtimes."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import runpy
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


SITE = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("GUIDE_LOCAL_WORK", SITE / ".local"))
PLATFORMS = ("bilibili", "xiaohongshu", "douyin")
SEARCH = "GTA6 攻略"
LIMIT = 10
POSTS = {
    "bilibili": ("www.bilibili.com", r"/video/(BV[0-9a-zA-Z]{10})/?"),
    "xiaohongshu": ("www.xiaohongshu.com", r"/(?:explore|search_result|discovery/item|note)/([a-fA-F0-9]{24})/?"),
    "douyin": ("www.douyin.com", r"/(video|note)/([0-9]{8,24})/?"),
}
IMAGE_DOMAINS = {
    "bilibili": ("hdslb.com", "biliimg.com", "bilibili.com"),
    "xiaohongshu": ("xhscdn.com", "xhscdn.net", "xhsimg.com"),
    "douyin": ("douyinpic.com", "douyincdn.com", "douyinstatic.com", "byteimg.com"),
}


class CaptureError(Exception):
    """A public, redacted status suitable for integration into the website."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cli(name):
    candidate = os.environ.get(name.upper() + "_BIN") or shutil.which(name)
    if not candidate:
        candidate = (WORK / "social-python/Scripts/bili.exe" if name == "bili"
                     else WORK / "social-cli/node_modules/@jackwener/opencli/dist/src/main.js")
    path = Path(candidate)
    if path.suffix.lower() == ".cmd" and name == "opencli":
        # npm shims require cmd.exe. Invoke their actual Node entry directly instead.
        if path.parent.name == ".bin":
            path = path.parent.parent / "@jackwener/opencli/dist/src/main.js"
        else:
            path = path.parent / "node_modules/@jackwener/opencli/dist/src/main.js"
    if not path.is_file():
        raise CaptureError("本机缺少 " + name + " 搜索组件。")
    if path.suffix.lower() in {".mjs", ".js", ".cjs"}:
        node = shutil.which("node")
        if not node:
            raise CaptureError("本机缺少 Node.js。")
        return [node, str(path.resolve())]
    return [str(path.resolve())]


def run(args, timeout=85):
    try:
        result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, check=False,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"})
    except subprocess.TimeoutExpired:
        raise CaptureError("本轮搜索超时。") from None
    if result.returncode:
        raw = (result.stdout + result.stderr).lower()
        if any(s in raw for s in ("browser_connect", "browser bridge", "extension not connected", "扩展未连接")):
            raise CaptureError("Chrome Browser Bridge 未连接，请在本机 Chrome 中连接扩展。")
        if any(s in raw for s in ("verification", "captcha", "验证码", "verify to continue")):
            raise CaptureError("平台要求在本机完成验证。")
        if any(s in raw for s in ("login", "登录", "sign in", "auth_required")):
            raise CaptureError("请在已连接的 Chrome 中登录该平台。")
        if any(s in raw for s in ("rate_limit", "rate limit", "请求过于频繁", "429", "-412")):
            raise CaptureError("平台暂时限制了查询频率。")
        raise CaptureError("搜索组件未成功返回结果。")
    try:
        return json.loads(result.stdout.lstrip("\ufeff"))
    except json.JSONDecodeError:
        raise CaptureError("搜索组件返回了无法解析的数据。") from None


def search(platform):
    skill_root = Path(os.environ.get("YICHEN_SKILLS_ROOT", WORK / "yichen-skills"))
    router = skill_root / "yichen-unified-search/scripts/route_search.py"
    if not router.is_file():
        raise CaptureError("本机缺少 yichen-unified-search 路由器。")
    args = [sys.executable, str(router), "--platform", platform, "--query", SEARCH, "--limit", str(LIMIT)]
    if platform != "bilibili":
        args += ["--days", "0"]
        if os.environ.get("OPENCLI_PROFILE"):
            args += ["--opencli-profile", os.environ["OPENCLI_PROFILE"]]
    plan = run(args, timeout=25)
    backend = "bili" if platform == "bilibili" else "opencli"
    if plan.get("status") != "ready" or plan.get("route", {}).get("platform") != platform:
        raise CaptureError("统一搜索未能生成该平台的公开只读搜索计划。")
    steps = plan.get("steps", [])
    if len(steps) != 1 or steps[0]["argv"][0] != backend:
        raise CaptureError("路由器返回了不受支持的搜索计划。")
    cmd = cli(backend)
    args = list(steps[0]["argv"][1:])
    if backend == "opencli":
        # The official npm adapters use all-time/all-content by default. Optional
        # enriched variants declare extra switches. Preserve all browser scope flags.
        options = run(cmd + [platform, "search", "--help", "-f", "json"], timeout=20)
        supported = {opt["name"] for opt in options["command_options"]}
        for flag, length in [("--content", 2), ("--days", 2), ("--enrich", 1)]:
            if flag in args and flag[2:] not in supported:
                start = args.index(flag)
                del args[start:start + length]
        args[args.index("-f") + 1] = "json"
    response = run(cmd + args)
    if isinstance(response, dict):
        if response.get("ok") is False:
            raise CaptureError("平台拒绝了本次公开搜索。")
        response = response.get("data", response.get("rows", response.get("results")))
    if not isinstance(response, list):
        raise CaptureError("平台返回的结果结构发生变化。")
    return response[:LIMIT]


def https_url(raw):
    if not isinstance(raw, str):
        return None
    raw = unescape(raw.strip())
    if raw.startswith("//"):
        raw = "https:" + raw
    try:
        u = urlsplit(raw)
        if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.port:
            return None
    except ValueError:
        return None
    return u._replace(scheme="https", fragment="")


def post(platform, row):
    host, pattern = POSTS[platform]
    raw = row.get("url", "")
    if platform == "bilibili" and not raw:
        raw = "https://" + host + "/video/" + str(row.get("bvid", ""))
    u = https_url(raw)
    if not u or u.hostname != host:
        return None
    match = re.fullmatch(pattern, u.path)
    if not match:
        return None
    path = "/explore/" + match[1] if platform == "xiaohongshu" else u.path
    url = urlunsplit(("https", host, path, "", ""))
    title = row.get("title") or row.get("desc")
    if not isinstance(title, str) or not title.strip():
        return None
    return {"title": unescape(title.strip())[:240], "author": str(row.get("author") or "")[:100],
            "url": url, "cover": image_url(platform, row.get("cover") or row.get("pic") or row.get("thumbnail"))}


def image_url(platform, raw):
    u = https_url(raw)
    if u and any(u.hostname == d or u.hostname.endswith("." + d) for d in IMAGE_DOMAINS[platform]):
        return u.geturl()
    return None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class PreviewMeta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.image = self.canonical = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta":
            name = a.get("property", a.get("name", ""))
            if name in ("og:image", "twitter:image") and not self.image:
                self.image = a.get("content")
            if name == "og:url":
                self.canonical = a.get("content")


def fill_cover(platform, item):
    if item["cover"]:
        return
    url = item["url"]
    if platform == "bilibili":
        bvid = urlsplit(url).path.strip("/").split("/")[-1]
        url = "https://api.bilibili.com/x/web-interface/view?bvid=" + bvid
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
        with build_opener(NoRedirect).open(req, timeout=6) as response:
            body = response.read(512 * 1024)
        if platform == "bilibili":
            data = json.loads(body)
            record = data.get("data") or {}
            if data.get("code") == 0 and record.get("bvid") == bvid:
                item["cover"] = image_url(platform, record.get("pic"))
        else:
            parser = PreviewMeta()
            parser.feed(body.decode("utf-8", "replace"))
            # Ignore login walls and generic share cards identifying another page.
            candidate = post(platform, {"url": parser.canonical, "title": "metadata"})
            if candidate and candidate["url"] == item["url"]:
                item["cover"] = image_url(platform, parser.image)
    except (OSError, ValueError, TypeError):
        pass


def capture(platform, old):
    previous = dict(old)
    previous["lastAttempt"] = now()
    try:
        rows = search(platform)
        old_covers = {i["url"]: i["cover"] for i in old["items"] if i.get("cover")}
        found = {}
        for row in rows:
            item = post(platform, row) if isinstance(row, dict) else None
            if item and item["url"] not in found:
                fill_cover(platform, item)
                item["cover"] = item["cover"] or old_covers.get(item["url"])
                found[item["url"]] = item
        if rows and not found:
            raise CaptureError("返回的作品链接或标题未能核验。")
        return {**previous, "source": "platform", "status": "ok" if found else "empty", "message": "" if found else "本次搜索无结果。",
                "lastSuccess": now(), "items": list(found.values())}
    except CaptureError as ex:
        return {**previous, "status": "error", "message": str(ex)}
    except (OSError, KeyError, TypeError, ValueError):
        return {**previous, "status": "error", "message": "本机搜索组件或结果格式异常。"}


def redfox_batch():
    if not os.environ.get("REDFOX_API_KEY"):
        raise SystemExit("红狐查询需要本机配置 REDFOX_API_KEY。")
    script = Path(os.environ.get("REDFOX_SCRIPT", WORK / "xiaohongshu-notes-search/scripts/fetch_xhs_hot_articles.py"))
    if not script.is_file():
        raise SystemExit("未找到本机红狐小红书搜索脚本。")
    from datetime import date, timedelta
    yesterday = date.today() - timedelta(days=1)
    fetch = runpy.run_path(str(script))["fetch_xhs_hot_notes"]
    rows = fetch(SEARCH, start_date=str(yesterday-timedelta(days=7)), end_date=str(yesterday),
                 page_size=50, max_retries=1)["articles"]
    items = []
    titles = set()
    for row in rows:
        title = (row.get("title") or "").strip()
        if title in titles or not re.search(r"GTA\s*(6|VI)|侠盗猎车手\s*6", title, re.I):
            continue
        if not re.search(r"攻略|开局|开荒|新手|获取|必拿|收集|支线|路线|密码|刷钱|穿搭|错过|任务|操作技巧|保险箱", title):
            continue
        cover = image_url("xiaohongshu", row.get("cover"))
        if not cover:
            continue
        titles.add(title)
        items.append({"title": title, "author": row.get("authorNickname", ""), "cover": cover,
                      "date": str(row.get("createTime") or "")[:10], "linkKind": "search",
                      "url": "https://www.xiaohongshu.com/search_result?" + urlencode({"keyword": title})})
        if len(items) == LIMIT:
            break
    if not items:
        raise SystemExit("本次没有匹配攻略的带图笔记，保留已有列表。")
    stamp = now()
    return {"source": "redfox", "items": items, "status": "ok", "message": "",
            "lastAttempt": stamp, "lastSuccess": stamp}


@contextmanager
def exclusive(output):
    # Kernel-released lock prevents scheduled/manual writers from racing, even
    # when a process dies. Store the lock outside the publishable data directory.
    import hashlib
    name = hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:24]
    with (Path(tempfile.gettempdir()) / ("leonida-social-" + name + ".lock")).open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise SystemExit("已有同一输出的采集任务在运行。") from None
        else:
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("已有同一输出的采集任务在运行。") from None
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=PLATFORMS)
    parser.add_argument("--redfox", action="store_true", help="使用本机红狐 Key 单次检索小红书")
    parser.add_argument("--output", type=Path, default=SITE / "src/social.json")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(output):
        report = json.loads(output.read_text(encoding="utf-8-sig")) if output.exists() else {"platforms": {}}
        for platform in PLATFORMS:
            report["platforms"].setdefault(platform, {"status": "pending", "message": "等待首次采集。",
                                                        "lastAttempt": None, "lastSuccess": None, "items": []})
        if args.redfox and args.platform not in (None,"xiaohongshu"):
            parser.error("--redfox 仅支持小红书")
        targets = ["xiaohongshu"] if args.redfox else ([args.platform] if args.platform else ["bilibili"])
        if not args.platform and not args.redfox and report["platforms"]["xiaohongshu"].get("source") != "redfox":
            targets.append("xiaohongshu")
        for index, platform in enumerate(targets):
            report["platforms"][platform] = redfox_batch() if args.redfox else capture(platform, report["platforms"][platform])
            result = report["platforms"][platform]
            print(platform, result["status"], len(result["items"]), result["message"], flush=True)
            if platform != "bilibili" and index + 1 < len(targets):
                time.sleep(5)
        report["updatedAt"] = now()
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as tmp:
            json.dump(report, tmp, ensure_ascii=False, indent=2)
        try:
            os.replace(tmp.name, output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
