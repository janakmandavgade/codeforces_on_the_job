# scrape_all_codeforces_async.py
import argparse
import asyncio
import os
import random
import re
import textwrap
import time
from collections import defaultdict
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import aiohttp
from bs4 import BeautifulSoup, NavigableString, Tag

# Use mirror by default because some regions/IPs get Cloudflare 403 on codeforces.com HTML pages.
WEB_BASE_CANDIDATES = (
    "https://mirror.codeforces.com",
    "https://codeforces.com",
)
WEB_BASE = WEB_BASE_CANDIDATES[0]
API_BASE_CANDIDATES = (
    "https://codeforces.com/api",
    f"{WEB_BASE}/api",
)
ACTIVE_API_BASE = API_BASE_CANDIDATES[0]
TUTORIAL_LABEL_KEYWORDS = (
    "tutorial",
    "editorial",
    "analysis",
    "solution",
    "solutions",
    "writeup",
    "write-up",
    "post-contest",
    "commentary",
    "upsolving",
)
TUTORIAL_URL_KEYWORDS = (
    "tutorial",
    "editorial",
    "analysis",
    "solution",
    "solutions",
    "writeup",
    "write-up",
    "upsolving",
    "razbor",
    "post-contest",
)
TUTORIAL_CONTEXT_KEYWORDS = (
    "announcement",
    "round",
    "educational",
    "div.",
    "codeforces",
    "cf",
)
NON_ENGLISH_TUTORIAL_MARKERS = (
    "(ru)",
    "[ru]",
    " russian",
    "russian ",
    "lang=ru",
    "locale=ru",
    "/ru/",
    "разбор",
    "обзор",
    "(cn)",
    "[cn]",
    "(zh)",
    "[zh]",
    " chinese",
    "chinese ",
    "lang=zh",
    "locale=zh",
    "lang=cn",
    "locale=cn",
    "/zh/",
    "/cn/",
    "中文版",
    "题解",
    "教程",
)
INVALID_PATH_CHARS = r'[<>:"/\\|?*\x00-\x1F]'
PDF_FALLBACK_WARNED = False
FAILED_TXT_MARKERS = (
    "Could not fetch statement",
    "Error while fetching problem",
    "Download failed for",
    "Retrying in",
    "Just a moment...",
)


class RequestRateLimiter:
    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = max(1, requests_per_minute)
        self._timestamps = deque()
        self._lock = asyncio.Lock()

    async def acquire(self):
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 60:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.requests_per_minute:
                    self._timestamps.append(now)
                    return

                wait_for = 60 - (now - self._timestamps[0]) + 0.01

            await asyncio.sleep(max(wait_for, 0.01))


class SpacingLimiter:
    """Enforces a global delay window between requests."""

    def __init__(self, min_delay_seconds: float, max_delay_seconds: float | None = None):
        self.min_delay = max(0.0, min_delay_seconds)
        self.max_delay = max(self.min_delay, max_delay_seconds if max_delay_seconds is not None else self.min_delay)
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        while True:
            async with self._lock:
                now = time.monotonic()
                wait_for = self._next_allowed - now
                if wait_for <= 0:
                    delay = random.uniform(self.min_delay, self.max_delay)
                    self._next_allowed = now + delay
                    return
            await asyncio.sleep(wait_for)


class BrowserPDFRenderer:
    def __init__(
        self,
        wait_until: str = "domcontentloaded",
        navigation_timeout_ms: int = 45000,
        content_timeout_ms: int = 12000,
        settle_ms: int = 250,
        render_retries: int = 2,
        restart_every: int = 200,
        node_max_old_space_mb: int = 8192,
    ):
        self._playwright = None
        self._browser = None
        self._context = None
        self.wait_until = wait_until
        self.navigation_timeout_ms = navigation_timeout_ms
        self.content_timeout_ms = content_timeout_ms
        self.settle_ms = settle_ms
        self.render_retries = max(1, render_retries)
        self.restart_every = max(1, restart_every)
        self.node_max_old_space_mb = max(2048, node_max_old_space_mb)
        self._render_count = 0
        self._active_renders = 0
        self._state_lock = asyncio.Lock()
        self._restart_lock = asyncio.Lock()

    async def _launch_browser(self):
        # Raise Node heap limit for Playwright driver to reduce V8 OOM crashes.
        node_opt = f"--max-old-space-size={self.node_max_old_space_mb}"
        existing = os.environ.get("NODE_OPTIONS", "")
        if node_opt not in existing:
            os.environ["NODE_OPTIONS"] = f"{existing} {node_opt}".strip()

        if self._playwright is None:
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=True)
        self._context = await self._browser.new_context()

    async def _close_browser_only(self):
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None

    async def start(self):
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is required for website-style PDF rendering. "
                "Install with: pip install playwright && playwright install chromium"
            ) from exc
        await self._launch_browser()

    async def _restart_browser(self):
        async with self._restart_lock:
            await self._close_browser_only()
            await self._launch_browser()
            self._render_count = 0

    async def _wait_for_mathjax(self, page):
        try:
            await page.evaluate(
                """
                async () => {
                    const mj = window.MathJax;
                    if (!mj) return;
                    try {
                        if (mj.startup && mj.startup.promise) {
                            await mj.startup.promise;
                        }
                        if (typeof mj.typesetPromise === "function") {
                            await mj.typesetPromise();
                        }
                    } catch (e) {
                        return;
                    }
                }
                """
            )
        except Exception:
            pass

    async def render_url_to_pdf(
        self,
        url: str,
        output_path: Path,
        expected_selector: str | None = None,
    ) -> bool:
        if self._context is None:
            await self._restart_browser()

        temp_path = output_path.with_name(output_path.name + ".tmp")
        need_restart = False
        success = False
        async with self._state_lock:
            self._active_renders += 1
        try:
            for _ in range(self.render_retries):
                for candidate_url in codeforces_url_candidates(url):
                    page = await self._context.new_page()
                    try:
                        await page.goto(candidate_url, wait_until=self.wait_until, timeout=self.navigation_timeout_ms)
                        if expected_selector:
                            await page.wait_for_selector(expected_selector, timeout=self.content_timeout_ms)
                        await self._wait_for_mathjax(page)
                        if self.settle_ms > 0:
                            await page.wait_for_timeout(self.settle_ms)
                        try:
                            temp_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        await page.pdf(
                            path=str(temp_path),
                            format="A4",
                            print_background=True,
                            prefer_css_page_size=True,
                            margin={"top": "12mm", "right": "10mm", "bottom": "12mm", "left": "10mm"},
                        )
                        os.replace(temp_path, output_path)
                        async with self._state_lock:
                            self._render_count += 1
                            if self._render_count >= self.restart_every:
                                need_restart = True
                        success = True
                        break
                    except Exception:
                        pass
                    finally:
                        if temp_path.exists():
                            try:
                                temp_path.unlink()
                            except OSError:
                                pass
                        await page.close()
                if success:
                    break
        finally:
            do_restart = False
            async with self._state_lock:
                self._active_renders -= 1
                if (need_restart or not success) and self._active_renders == 0:
                    do_restart = True
            if do_restart:
                await self._restart_browser()
        return success

    async def close(self):
        await self._close_browser_only()
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None


def sanitize_path_component(text: str, max_len: int = 160, underscore_spaces: bool = False) -> str:
    cleaned = re.sub(INVALID_PATH_CHARS, "", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if underscore_spaces:
        cleaned = cleaned.replace(" ", "_")
    cleaned = cleaned.rstrip(". ")
    return cleaned[:max_len] if cleaned else "untitled"


def normalize_cf_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.netloc:
        return urljoin(WEB_BASE, url)

    host = parsed.netloc.lower()
    if "codeforces.com" in host:
        base = urlparse(WEB_BASE)
        return urlunparse(
            (base.scheme, base.netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)
        )
    return url


def codeforces_url_candidates(url: str) -> list[str]:
    parsed = urlparse(url)
    if not parsed.netloc:
        return [urljoin(WEB_BASE, url)]

    host = parsed.netloc.lower()
    if "codeforces.com" not in host:
        return [url]

    candidates = []
    for base_url in WEB_BASE_CANDIDATES:
        base = urlparse(base_url)
        candidate = urlunparse(
            (base.scheme, base.netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)
        )
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def natural_key(s: str):
    return [int(x) if x.isdigit() else x for x in re.findall(r"[A-Za-z]+|\d+", s)]


def is_tutorial_link_candidate(label_text: str, full_url: str, contest_id: int) -> bool:
    label = (label_text or "").lower()
    href = (full_url or "").lower()
    contest_token = str(contest_id)

    if any(marker in label for marker in NON_ENGLISH_TUTORIAL_MARKERS):
        return False
    if any(marker in href for marker in NON_ENGLISH_TUTORIAL_MARKERS):
        return False

    if any(k in label for k in TUTORIAL_LABEL_KEYWORDS):
        return True
    if any(k in href for k in TUTORIAL_URL_KEYWORDS):
        return True

    # Some pages label this as "Announcement" and point to a blog entry.
    if "/blog/entry/" in href:
        if any(k in label for k in TUTORIAL_CONTEXT_KEYWORDS):
            return True
        if contest_token in label or f"/contest/{contest_token}" in href:
            return True

    return False


def output_extension(output_format: str) -> str:
    return {"md": "md", "txt": "txt", "pdf": "pdf"}[output_format]


def retry_delay_seconds(attempt: int, base_seconds: float, max_seconds: float) -> float:
    exp = max(0, attempt - 1)
    return min(max_seconds, base_seconds * (2 ** min(exp, 8)))


PDF_FORBIDDEN_MARKERS = (
    "403 forbidden",
    "nginx/1.27.4",
    "error 403",
    "access denied",
)


def pdf_contains_forbidden_marker(path: Path) -> bool:
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(path))
        first_page_text = ""
        if reader.pages:
            first_page_text = reader.pages[0].extract_text() or ""
        text = first_page_text.lower()
        return any(marker in text for marker in PDF_FORBIDDEN_MARKERS)
    except Exception:
        try:
            raw = path.read_bytes()
        except OSError:
            return False
        raw_lower = raw.lower()
        return any(marker.encode("utf-8") in raw_lower for marker in PDF_FORBIDDEN_MARKERS)


def is_valid_pdf_file(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    try:
        size = path.stat().st_size
        if size < 1024:
            return False
        with path.open("rb") as f:
            head = f.read(5)
            if head != b"%PDF-":
                return False
            if size > 2048:
                f.seek(max(0, size - 2048))
            tail = f.read()
        if b"%%EOF" not in tail:
            return False
        if pdf_contains_forbidden_marker(path):
            return False
        return True
    except OSError:
        return False


def clean_if_broken_pdf(path: Path) -> bool:
    if not path.exists():
        return False
    if is_valid_pdf_file(path):
        return True
    try:
        path.unlink()
    except OSError:
        pass
    return False


def is_pdf_payload(content_type: str, payload: bytes) -> bool:
    ctype = (content_type or "").lower()
    if "application/pdf" in ctype:
        return True
    return payload.startswith(b"%PDF")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_bytes(data)
    os.replace(temp_path, path)


def contest_needs_tutorial_scan(contest_dir: Path, output_format: str, skip_existing: bool) -> bool:
    if not skip_existing:
        return True

    valid_tutorial_found = False

    for path in contest_dir.glob("*_tutorial_*"):
        if not path.is_file():
            continue

        if path.suffix == ".tmp":
            try:
                path.unlink()
            except OSError:
                pass
            continue

        if path.suffix == ".pdf":
            if clean_if_broken_pdf(path):
                valid_tutorial_found = True
            else:
                return True
            continue

        if path.suffix in {".md", ".txt"}:
            if path.suffix == ".txt" and txt_has_failure_marker(path):
                try:
                    path.unlink()
                except OSError:
                    pass
                return True
            valid_tutorial_found = True
            continue

        if path.suffix == ".failed":
            return True

    failed_markers = list(contest_dir.glob("*_tutorial_*.failed.txt"))
    if failed_markers:
        return True

    return not valid_tutorial_found


def output_already_exists(file_base: Path, output_format: str) -> bool:
    temp_pdf = file_base.with_suffix(".pdf.tmp")
    if temp_pdf.exists():
        try:
            temp_pdf.unlink()
        except OSError:
            pass

    if output_format == "pdf":
        md_path = file_base.with_suffix(".md")
        if md_path.exists():
            return True
        pdf_path = file_base.with_suffix(".pdf")
        return clean_if_broken_pdf(pdf_path)
    return file_base.with_suffix(f".{output_extension(output_format)}").exists()


def txt_has_failure_marker(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        # Read a prefix only; failure files are short and this avoids heavy IO.
        head = path.read_text(encoding="utf-8", errors="ignore")[:2000]
    except OSError:
        return False
    head_lower = head.lower()
    return any(marker.lower() in head_lower for marker in FAILED_TXT_MARKERS)


def should_skip_problem(file_base: Path, output_format: str, skip_existing: bool) -> bool:
    if not skip_existing:
        return False

    md_path = file_base.with_suffix(".md")
    pdf_path = file_base.with_suffix(".pdf")
    txt_path = file_base.with_suffix(".txt")

    # Always skip if high-value output already exists.
    if md_path.exists():
        return True
    if clean_if_broken_pdf(pdf_path):
        return True

    # If a TXT file contains failure text from older runs, delete and re-fetch.
    if txt_has_failure_marker(txt_path):
        try:
            txt_path.unlink()
        except OSError:
            pass
        return False

    # For txt mode, keep skipping valid existing txt files.
    if output_format == "txt" and txt_path.exists():
        return True

    # For md/pdf mode, don't skip based on valid txt; allow upgrade to md/pdf.
    return False


async def api_get(
    session: aiohttp.ClientSession,
    path: str,
    api_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
):
    global ACTIVE_API_BASE

    ordered_bases = [ACTIVE_API_BASE] + [b for b in API_BASE_CANDIDATES if b != ACTIVE_API_BASE]
    last_error = None

    for base in ordered_bases:
        url = f"{base}/{path}"
        try:
            if api_spacing_limiter is not None:
                await api_spacing_limiter.acquire()
            if rpm_limiter is not None:
                await rpm_limiter.acquire()

            async with session.get(url, timeout=60) as resp:
                # Retry on endpoint-level blocking/outage.
                if resp.status in (403, 429, 500, 502, 503, 504):
                    last_error = RuntimeError(f"API endpoint blocked/unavailable: {resp.status} at {url}")
                    continue
                resp.raise_for_status()
                data = await resp.json()
                if data.get("status") != "OK":
                    comment = str(data.get("comment", ""))
                    # Host-agnostic API failures should not fail over.
                    raise RuntimeError(f"API error for {path}: {comment or data}")

                if base != ACTIVE_API_BASE:
                    print(f"Switched API endpoint to: {base}")
                    ACTIVE_API_BASE = base
                return data["result"]
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
            last_error = exc
            continue

    raise RuntimeError(
        f"All API endpoints failed for {path}. Last error: {last_error}"
    )


def decode_html_response(resp: aiohttp.ClientResponse, raw: bytes) -> str:
    encodings = []
    if resp.charset:
        encodings.append(resp.charset)
    encodings.extend(["utf-8", "cp1251", "latin-1"])

    tried = set()
    for enc in encodings:
        if not enc or enc.lower() in tried:
            continue
        tried.add(enc.lower())
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue

    fallback = encodings[0] if encodings else "utf-8"
    return raw.decode(fallback, errors="replace")


async def fetch_html(
    session: aiohttp.ClientSession,
    url: str,
    retries: int = 4,
    page_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
) -> str:
    backoff = 1.0
    for _ in range(retries):
        for candidate_url in codeforces_url_candidates(url):
            try:
                if page_spacing_limiter is not None:
                    await page_spacing_limiter.acquire()
                if rpm_limiter is not None:
                    await rpm_limiter.acquire()
                async with session.get(candidate_url, timeout=45) as resp:
                    if resp.status == 200:
                        raw = await resp.read()
                        return decode_html_response(resp, raw)
                    if resp.status in (403, 429, 500, 502, 503, 504):
                        continue
            except (aiohttp.ClientError, asyncio.TimeoutError):
                continue
        await asyncio.sleep(backoff)
        backoff *= 2
    return ""


async def fetch_statement_text(
    session: aiohttp.ClientSession,
    contest_id: int,
    index: str,
    page_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
) -> str:
    urls = [
        f"{WEB_BASE}/problemset/problem/{contest_id}/{index}",
        f"{WEB_BASE}/contest/{contest_id}/problem/{index}",
    ]
    for url in urls:
        html = await fetch_html(
            session,
            url,
            page_spacing_limiter=page_spacing_limiter,
            rpm_limiter=rpm_limiter,
        )
        if not html:
            continue
        soup = BeautifulSoup(html, "html.parser")
        ps = soup.select_one("div.problem-statement")
        if ps:
            return node_to_markdown(ps)
    return ""


async def fetch_pdf_bytes(
    session: aiohttp.ClientSession,
    url: str,
    page_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
    timeout_seconds: int = 60,
) -> bytes | None:
    for candidate_url in codeforces_url_candidates(url):
        try:
            if page_spacing_limiter is not None:
                await page_spacing_limiter.acquire()
            if rpm_limiter is not None:
                await rpm_limiter.acquire()
            async with session.get(candidate_url, timeout=timeout_seconds) as resp:
                if resp.status != 200:
                    continue
                payload = await resp.read()
                ctype = resp.headers.get("Content-Type", "")
                if is_pdf_payload(ctype, payload):
                    return payload
        except (aiohttp.ClientError, asyncio.TimeoutError):
            continue
    return None


def problem_candidate_urls(contest_id: int, index: str):
    return [
        f"{WEB_BASE}/problemset/problem/{contest_id}/{index}",
        f"{WEB_BASE}/contest/{contest_id}/problem/{index}",
    ]


def normalize_md(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned.strip())
    return cleaned + "\n" if cleaned else ""


def markdown_to_text(markdown: str) -> str:
    text = markdown
    text = re.sub(r"```[a-zA-Z0-9_-]*\n", "", text)
    text = text.replace("```", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    return normalize_md(text)


def save_pdf_from_text(path: Path, title: str, body: str) -> bool:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        return False

    page_w, page_h = A4
    margin_x = 36
    margin_y = 40
    usable_chars = 100

    temp_path = path.with_name(path.name + ".tmp")
    c = canvas.Canvas(str(temp_path), pagesize=A4)
    text_obj = c.beginText(margin_x, page_h - margin_y)
    text_obj.setFont("Courier", 9)

    def write_line(line: str):
        nonlocal text_obj
        safe = line.encode("latin-1", errors="replace").decode("latin-1")
        text_obj.textLine(safe)
        if text_obj.getY() < margin_y:
            c.drawText(text_obj)
            c.showPage()
            text_obj = c.beginText(margin_x, page_h - margin_y)
            text_obj.setFont("Courier", 9)

    for line in (title + "\n\n" + body).splitlines():
        wrapped = textwrap.wrap(line, width=usable_chars) or [""]
        for segment in wrapped:
            write_line(segment)

    c.drawText(text_obj)
    c.save()
    try:
        os.replace(temp_path, path)
    except OSError:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True


def save_content(path_no_ext: Path, title: str, markdown_body: str, output_format: str):
    global PDF_FALLBACK_WARNED

    if output_format == "md":
        out_path = path_no_ext.with_suffix(".md")
        out_path.write_text(normalize_md(f"# {title}\n\n{markdown_body}"), encoding="utf-8")
        return {"status": "saved", "kind": "md", "path": out_path}

    if output_format == "txt":
        out_path = path_no_ext.with_suffix(".txt")
        text = markdown_to_text(f"# {title}\n\n{markdown_body}")
        out_path.write_text(text, encoding="utf-8")
        return {"status": "saved", "kind": "txt", "path": out_path}

    # PDF output
    out_path = path_no_ext.with_suffix(".pdf")
    text = markdown_to_text(markdown_body)
    if save_pdf_from_text(out_path, title, text):
        return {"status": "saved", "kind": "pdf", "path": out_path}

    # Fallback to TXT if reportlab is unavailable.
    fallback_path = path_no_ext.with_suffix(".txt")
    fallback_text = markdown_to_text(f"# {title}\n\n{markdown_body}")
    fallback_path.write_text(fallback_text, encoding="utf-8")
    if not PDF_FALLBACK_WARNED:
        print(
            "reportlab not found; fell back to .txt output. "
            "Install reportlab for PDF output."
        )
        PDF_FALLBACK_WARNED = True
    return {"status": "saved", "kind": "pdf_fallback_txt", "path": fallback_path}


def inline_to_markdown(node) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""

    name = node.name.lower()
    if name == "br":
        return "\n"
    if name == "a":
        text = "".join(inline_to_markdown(c) for c in node.children).strip() or node.get_text(strip=True)
        href = node.get("href", "").strip()
        if href:
            href = normalize_cf_url(urljoin(WEB_BASE, href))
            return f"[{text}]({href})"
        return text
    if name == "code":
        text = node.get_text(" ", strip=True).replace("`", "\\`")
        return f"`{text}`" if text else ""
    if name == "img":
        alt = node.get("alt", "").strip() or "image"
        src = node.get("src", "").strip()
        if src:
            src = normalize_cf_url(urljoin(WEB_BASE, src))
            return f"![{alt}]({src})"
        return ""

    return "".join(inline_to_markdown(c) for c in node.children)


def list_to_markdown(node: Tag, ordered: bool) -> str:
    lines = []
    count = 1
    for li in node.find_all("li", recursive=False):
        content = "".join(inline_to_markdown(c) for c in li.children).strip()
        if not content:
            content = li.get_text(" ", strip=True)
        prefix = f"{count}. " if ordered else "- "
        lines.append(prefix + content)
        count += 1
    return "\n".join(lines) + "\n\n" if lines else ""


def node_to_markdown(root: Tag) -> str:
    parts = []
    block_tags = {
        "div",
        "section",
        "article",
        "p",
        "blockquote",
        "ul",
        "ol",
        "pre",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "table",
    }

    for child in root.children:
        if isinstance(child, NavigableString):
            text = str(child).strip()
            if text:
                parts.append(text + "\n\n")
            continue
        if not isinstance(child, Tag):
            continue

        name = child.name.lower()
        if name in {"script", "style"}:
            continue
        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(name[1])
            title = child.get_text(" ", strip=True)
            if title:
                parts.append(f"{'#' * level} {title}\n\n")
            continue
        if name == "pre":
            code = child.get_text("\n", strip=False).rstrip()
            if code:
                parts.append(f"```text\n{code}\n```\n\n")
            continue
        if name == "ul":
            parts.append(list_to_markdown(child, ordered=False))
            continue
        if name == "ol":
            parts.append(list_to_markdown(child, ordered=True))
            continue
        if name == "table":
            table_text = child.get_text("\n", strip=True)
            if table_text:
                parts.append(f"```text\n{table_text}\n```\n\n")
            continue
        if name in block_tags:
            text = "".join(inline_to_markdown(c) for c in child.children).strip()
            if text:
                parts.append(text + "\n\n")
            continue

        text = inline_to_markdown(child).strip()
        if text:
            parts.append(text + "\n\n")

    return normalize_md("".join(parts))


async def fetch_contest_tutorial_links(
    sem: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    contest_id: int,
    page_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
):
    urls = [
        f"{WEB_BASE}/contest/{contest_id}",
        f"{WEB_BASE}/gym/{contest_id}",
    ]
    links = []
    seen = set()

    for url in urls:
        async with sem:
            html = await fetch_html(
                session,
                url,
                page_spacing_limiter=page_spacing_limiter,
                rpm_limiter=rpm_limiter,
            )
        if not html:
            continue

        soup = BeautifulSoup(html, "html.parser")
        for a in soup.select("a[href]"):
            label = a.get_text(" ", strip=True)
            href = a.get("href", "").strip()
            full = normalize_cf_url(urljoin(WEB_BASE, href))
            if not href:
                continue
            if not full.startswith(WEB_BASE):
                continue
            if is_tutorial_link_candidate(label, full, contest_id):
                key = (label.lower(), full)
                if key not in seen:
                    seen.add(key)
                    links.append((label, full))

    return links


async def fetch_tutorial_content(
    sem: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    title: str,
    url: str,
    page_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
):
    async with sem:
        html = await fetch_html(
            session,
            url,
            page_spacing_limiter=page_spacing_limiter,
            rpm_limiter=rpm_limiter,
        )
    if not html:
        return ""

    soup = BeautifulSoup(html, "html.parser")

    content_node = (
        soup.select_one("div.ttypography")
        or soup.select_one("div.content")
        or soup.select_one("article")
        or soup.body
    )
    if not content_node:
        return ""

    body_text = node_to_markdown(content_node)
    if not body_text:
        return ""

    return normalize_md(f"Source: {url}\n\n{body_text}")


async def worker(
    sem: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    task,
):
    (
        cid,
        cname,
        idx,
        pname,
        out_root,
        output_format,
        page_spacing_limiter,
        rpm_limiter,
        pdf_renderer,
        pdf_render_sem,
        retry_base_seconds,
        retry_max_seconds,
        retry_log_every,
    ) = task
    contest_dir = out_root / f"{cid} - {sanitize_path_component(cname)}"
    contest_dir.mkdir(parents=True, exist_ok=True)

    problem_file_name = f"{cid}_{idx}_{sanitize_path_component(pname, underscore_spaces=True)}"
    file_base = contest_dir / problem_file_name
    fail_path = contest_dir / f"{cid}_{idx}_{sanitize_path_component(pname, underscore_spaces=True)}.failed.txt"

    attempt = 0
    while True:
        attempt += 1
        try:
            if output_format == "pdf":
                if pdf_renderer is None or pdf_render_sem is None:
                    fail_path.write_text("PDF renderer not initialized.", encoding="utf-8")
                    return {"status": "failed", "kind": "pdf_renderer_missing", "path": fail_path}

            pdf_path = file_base.with_suffix(".pdf")
            for source_url in problem_candidate_urls(cid, idx):
                # Some CF problems are served as direct PDF documents.
                async with sem:
                    direct_pdf = await fetch_pdf_bytes(
                        session,
                        source_url,
                        page_spacing_limiter=page_spacing_limiter,
                        rpm_limiter=rpm_limiter,
                    )
                if direct_pdf:
                    atomic_write_bytes(pdf_path, direct_pdf)
                    try:
                        fail_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return {"status": "saved", "kind": "pdf_direct", "path": pdf_path}

                async with pdf_render_sem:
                    ok = await pdf_renderer.render_url_to_pdf(
                        source_url,
                        pdf_path,
                        expected_selector="div.problem-statement",
                    )
                if not ok:
                    # Fallback: render without strict selector for non-standard pages.
                    async with pdf_render_sem:
                        ok = await pdf_renderer.render_url_to_pdf(
                            source_url,
                            pdf_path,
                            expected_selector=None,
                        )
                if ok:
                    try:
                        fail_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return {"status": "saved", "kind": "pdf_website", "path": pdf_path}

                result = {"status": "failed", "kind": "pdf_render", "path": fail_path}
            else:
                async with sem:
                    text = await fetch_statement_text(
                        session,
                        cid,
                        idx,
                        page_spacing_limiter=page_spacing_limiter,
                        rpm_limiter=rpm_limiter,
                    )

                if text:
                    title = f"{cid}{idx} - {pname}"
                    save_result = save_content(file_base, title, text, output_format)
                    try:
                        fail_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return save_result
                result = {"status": "failed", "kind": "problem_fetch", "path": fail_path}
        except Exception as exc:
            result = {"status": "failed", "kind": "problem_exception", "path": fail_path}
            fail_path.write_text(f"Error while fetching problem: {exc}", encoding="utf-8")

        if result["kind"] == "pdf_renderer_missing":
            return result

        delay = retry_delay_seconds(attempt, retry_base_seconds, retry_max_seconds)
        fail_path.write_text(
            (
                f"Download failed for {cid}{idx} - {pname}\n"
                f"Reason: {result['kind']}\n"
                f"Attempt: {attempt}\n"
                f"Retrying in {delay:.2f} seconds."
            ),
            encoding="utf-8",
        )
        if attempt == 1 or attempt % retry_log_every == 0:
            print(
                f"Retry problem {cid}{idx} (attempt {attempt}) "
                f"after {delay:.2f}s due to {result['kind']}"
            )
        await asyncio.sleep(delay)


async def save_contest_tutorials(
    sem: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    contest_items,
    out_root: Path,
    output_format: str,
    pdf_renderer: BrowserPDFRenderer | None,
    pdf_render_sem: asyncio.Semaphore | None,
    retry_base_seconds: float,
    retry_max_seconds: float,
    retry_log_every: int,
    skip_existing: bool,
    page_spacing_limiter: SpacingLimiter | None = None,
    rpm_limiter: RequestRateLimiter | None = None,
):
    saved = 0
    failed = 0
    tutorial_tasks = []
    skipped_existing = 0

    print("Preparing tutorial tasks...")
    for i, (cid, cname) in enumerate(contest_items, start=1):
        contest_dir = out_root / f"{cid} - {sanitize_path_component(cname)}"
        contest_dir.mkdir(parents=True, exist_ok=True)

        if not contest_needs_tutorial_scan(contest_dir, output_format, skip_existing):
            skipped_existing += 1
            if i % 100 == 0 or i == len(contest_items):
                print(f"Tutorial discovery: {i}/{len(contest_items)} contests scanned")
            continue

        tutorial_links = await fetch_contest_tutorial_links(
            sem,
            session,
            cid,
            page_spacing_limiter=page_spacing_limiter,
            rpm_limiter=rpm_limiter,
        )
        if tutorial_links:
            for pos, (title, url) in enumerate(tutorial_links, start=1):
                file_base = contest_dir / (
                    f"{cid}_tutorial_{pos}_{sanitize_path_component(title, underscore_spaces=True)}"
                )
                if skip_existing and output_already_exists(file_base, output_format):
                    continue
                tutorial_tasks.append((cid, pos, title, url, file_base))

        if i % 100 == 0 or i == len(contest_items):
            print(f"Tutorial discovery: {i}/{len(contest_items)} contests scanned")

    total_tutorials = len(tutorial_tasks)
    print(f"Tutorial tasks: {total_tutorials} | Skipped existing: {skipped_existing}")

    done = 0
    for cid, pos, title, url, file_base in tutorial_tasks:
        if output_format == "pdf":
            if pdf_renderer is None or pdf_render_sem is None:
                failed += 1
            else:
                pdf_path = file_base.with_suffix(".pdf")
                attempt = 0
                while True:
                    attempt += 1
                    # Some tutorial links may already be PDF files.
                    async with sem:
                        direct_pdf = await fetch_pdf_bytes(
                            session,
                            url,
                            page_spacing_limiter=page_spacing_limiter,
                            rpm_limiter=rpm_limiter,
                        )
                    if direct_pdf:
                        atomic_write_bytes(pdf_path, direct_pdf)
                        saved += 1
                        break

                    async with pdf_render_sem:
                        ok = await pdf_renderer.render_url_to_pdf(
                            url,
                            pdf_path,
                            expected_selector="div.ttypography, div.content, article, body",
                        )
                    if not ok:
                        async with pdf_render_sem:
                            ok = await pdf_renderer.render_url_to_pdf(
                                url,
                                pdf_path,
                                expected_selector=None,
                            )
                    if ok:
                        saved += 1
                        break
                    delay = retry_delay_seconds(attempt, retry_base_seconds, retry_max_seconds)
                    if attempt == 1 or attempt % retry_log_every == 0:
                        print(
                            f"Retry tutorial {cid} #{pos} (attempt {attempt}) "
                            f"after {delay:.2f}s"
                        )
                    await asyncio.sleep(delay)
        else:
            attempt = 0
            while True:
                attempt += 1
                tutorial_markdown = await fetch_tutorial_content(
                    sem,
                    session,
                    title,
                    url,
                    page_spacing_limiter=page_spacing_limiter,
                    rpm_limiter=rpm_limiter,
                )
                if tutorial_markdown:
                    page_title = title
                    save_result = save_content(file_base, page_title, tutorial_markdown, output_format)
                    if save_result["status"] == "saved":
                        saved += 1
                        break
                delay = retry_delay_seconds(attempt, retry_base_seconds, retry_max_seconds)
                if attempt == 1 or attempt % retry_log_every == 0:
                    print(
                        f"Retry tutorial {cid} #{pos} (attempt {attempt}) "
                        f"after {delay:.2f}s"
                    )
                await asyncio.sleep(delay)

        done += 1
        if done % 50 == 0 or done == total_tutorials:
            print(f"Tutorial progress: {done}/{total_tutorials} | saved={saved} failed={failed}")

    return saved, failed


async def main_async(args):
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.retry_log_every < 1:
        args.retry_log_every = 1
    if args.retry_base_seconds <= 0:
        args.retry_base_seconds = 0.5
    if args.retry_max_seconds < args.retry_base_seconds:
        args.retry_max_seconds = args.retry_base_seconds
    print(f"Output directory: {out_root.resolve()}")
    print(f"Requested output format: {args.output_format}")

    effective_rpm = 0
    if args.server_limit_per_minute > 0:
        effective_rpm = max(1, args.server_limit_per_minute - args.limit_buffer)
    elif args.requests_per_minute > 0:
        effective_rpm = args.requests_per_minute
    rpm_limiter = RequestRateLimiter(effective_rpm) if effective_rpm > 0 else None
    api_spacing_limiter = SpacingLimiter(
        args.api_min_interval_seconds, args.api_min_interval_seconds
    )
    if args.page_delay_max_ms < args.page_delay_min_ms:
        args.page_delay_max_ms = args.page_delay_min_ms
    page_spacing_limiter = SpacingLimiter(
        args.page_delay_min_ms / 1000.0, args.page_delay_max_ms / 1000.0
    )
    if effective_rpm > 0:
        print(
            f"Rate limit enabled: {effective_rpm} requests/minute "
            f"(buffer={args.limit_buffer}, server_limit={args.server_limit_per_minute})"
        )
    else:
        print("Rate limit disabled.")
    print(
        f"API pacing: 1 request every {args.api_min_interval_seconds:.2f}s "
        f"(Codeforces API rule safe mode)"
    )
    print(
        f"Page pacing: random delay {args.page_delay_min_ms}ms to {args.page_delay_max_ms}ms "
        "(~2-3 req/s)"
    )
    print(
        "Retry policy: retry until success "
        f"(base={args.retry_base_seconds:.2f}s, max={args.retry_max_seconds:.2f}s, "
        f"log_every={args.retry_log_every})"
    )

    pdf_renderer = None
    pdf_render_sem = None
    if args.output_format == "pdf":
        pdf_renderer = BrowserPDFRenderer(
            wait_until=args.pdf_wait_until,
            navigation_timeout_ms=args.pdf_nav_timeout_ms,
            content_timeout_ms=args.pdf_content_timeout_ms,
            settle_ms=args.pdf_settle_ms,
            render_retries=args.pdf_render_retries,
            restart_every=args.pdf_restart_every,
            node_max_old_space_mb=args.node_max_old_space_mb,
        )
        await pdf_renderer.start()
        pdf_render_sem = asyncio.Semaphore(args.pdf_browser_concurrency)
        print(
            "PDF rendering mode: website (browser), "
            f"concurrency={args.pdf_browser_concurrency}, "
            f"wait_until={args.pdf_wait_until}, "
            f"nav_timeout={args.pdf_nav_timeout_ms}ms, "
            f"content_timeout={args.pdf_content_timeout_ms}ms, "
            f"restart_every={args.pdf_restart_every}"
        )

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CodeforcesAsyncScraper/1.0"
    }
    connector = aiohttp.TCPConnector(limit=0)  # we control concurrency via semaphore

    try:
        async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
            print("Loading contest list...")
            contests = await api_get(
                session,
                "contest.list",
                api_spacing_limiter=api_spacing_limiter,
                rpm_limiter=rpm_limiter,
            )

            print("Loading problemset metadata...")
            problemset = await api_get(
                session,
                "problemset.problems",
                api_spacing_limiter=api_spacing_limiter,
                rpm_limiter=rpm_limiter,
            )
            problems = problemset["problems"]

            problems_by_contest = defaultdict(list)
            for p in problems:
                cid = p.get("contestId")
                idx = p.get("index")
                name = p.get("name")
                if cid and idx and name:
                    problems_by_contest[cid].append((idx, name))

            contest_items = [(c["id"], c["name"]) for c in contests if c["id"] in problems_by_contest]
            contest_items.sort(key=lambda x: x[0])  # oldest -> newest

            if args.limit_contests > 0:
                contest_items = contest_items[: args.limit_contests]

            tasks = []
            skipped = 0

            print("Preparing tasks...")
            for cid, cname in contest_items:
                plist = sorted(problems_by_contest[cid], key=lambda x: natural_key(x[0]))
                contest_dir = out_root / f"{cid} - {sanitize_path_component(cname)}"
                contest_dir.mkdir(parents=True, exist_ok=True)

                for idx, pname in plist:
                    file_base = contest_dir / (
                        f"{cid}_{idx}_{sanitize_path_component(pname, underscore_spaces=True)}"
                    )
                    if should_skip_problem(file_base, args.output_format, args.skip_existing):
                        skipped += 1
                        continue
                    tasks.append(
                        (
                            cid,
                            cname,
                            idx,
                            pname,
                            out_root,
                            args.output_format,
                            page_spacing_limiter,
                            rpm_limiter,
                            pdf_renderer,
                            pdf_render_sem,
                            args.retry_base_seconds,
                            args.retry_max_seconds,
                            args.retry_log_every,
                        )
                    )

            print(f"Contests: {len(contest_items)}")
            print(f"Tasks: {len(tasks)} | Skipped existing: {skipped}")
            print(f"Concurrency: {args.concurrency}")

            sem = asyncio.Semaphore(args.concurrency)
            max_inflight = max(args.max_inflight_tasks, args.concurrency)
            pending = set()
            task_iter = iter(tasks)

            saved = failed = done = 0
            saved_kinds = {
                "md": 0,
                "txt": 0,
                "pdf": 0,
                "pdf_fallback_txt": 0,
                "pdf_website": 0,
                "pdf_direct": 0,
            }
            printed_samples = 0

            def fill_pending():
                while len(pending) < max_inflight:
                    try:
                        task_payload = next(task_iter)
                    except StopIteration:
                        break
                    pending.add(asyncio.create_task(worker(sem, session, task_payload)))

            fill_pending()
            while pending:
                done_set, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for fut in done_set:
                    result = await fut
                    done += 1
                    if result["status"] == "saved":
                        saved += 1
                        kind = result["kind"]
                        if kind in saved_kinds:
                            saved_kinds[kind] += 1
                        if args.verbose and printed_samples < args.verbose_samples:
                            print(f"Saved [{kind}]: {result['path']}")
                            printed_samples += 1
                    else:
                        failed += 1
                        if args.verbose and printed_samples < args.verbose_samples:
                            print(f"Failed [{result['kind']}]: {result['path']}")
                            printed_samples += 1

                    if done % 100 == 0 or done == len(tasks):
                        print(f"Progress: {done}/{len(tasks)} | saved={saved} failed={failed}")
                fill_pending()

            print("\nDone.")
            print(f"Saved:   {saved}")
            print(f"Failed:  {failed}")
            print(f"Skipped: {skipped}")
            print(
                "Saved by format: "
                f"pdf={saved_kinds['pdf']}, "
                f"pdf_website={saved_kinds['pdf_website']}, "
                f"pdf_direct={saved_kinds['pdf_direct']}, "
                f"txt={saved_kinds['txt']}, "
                f"md={saved_kinds['md']}, "
                f"pdf_fallback_txt={saved_kinds['pdf_fallback_txt']}"
            )
            if args.output_format == "pdf" and saved_kinds["pdf_fallback_txt"] > 0:
                print(
                    "PDF fallback detected. Install reportlab to generate PDF files instead of TXT."
                )

            if args.save_tutorials:
                print("\nFetching tutorial/editorial pages...")
                tut_saved, tut_failed = await save_contest_tutorials(
                    sem,
                    session,
                    contest_items,
                    out_root,
                    args.output_format,
                    pdf_renderer=pdf_renderer,
                    pdf_render_sem=pdf_render_sem,
                    retry_base_seconds=args.retry_base_seconds,
                    retry_max_seconds=args.retry_max_seconds,
                    retry_log_every=args.retry_log_every,
                    skip_existing=args.skip_existing,
                    page_spacing_limiter=page_spacing_limiter,
                    rpm_limiter=rpm_limiter,
                )
                print(f"Tutorials saved:  {tut_saved}")
                print(f"Tutorials failed: {tut_failed}")
    finally:
        if pdf_renderer is not None:
            await pdf_renderer.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="all_contests_async", help="Output root folder")
    p.add_argument("--concurrency", type=int, default=40, help="Concurrent requests (try 20-60)")
    p.add_argument(
        "--max-inflight-tasks",
        type=int,
        default=200,
        help="Cap on in-memory asyncio tasks to avoid memory spikes",
    )
    p.add_argument("--limit-contests", type=int, default=0, help="0 = all contests")
    p.add_argument("--skip-existing", action="store_true", help="Skip already downloaded files")
    p.add_argument(
        "--requests-per-minute",
        type=int,
        default=0,
        help="Global request cap per minute across API + pages (0 = disabled)",
    )
    p.add_argument(
        "--server-limit-per-minute",
        type=int,
        default=0,
        help="Known server limit per minute; effective cap becomes server_limit - limit_buffer",
    )
    p.add_argument(
        "--limit-buffer",
        type=int,
        default=3,
        help="Safety margin subtracted from --server-limit-per-minute",
    )
    p.add_argument(
        "--api-min-interval-seconds",
        type=float,
        default=2.0,
        help="Minimum delay between API calls (Codeforces allows max 1 call per 2 seconds)",
    )
    p.add_argument(
        "--page-delay-min-ms",
        type=int,
        default=300,
        help="Minimum delay between non-API page requests in milliseconds",
    )
    p.add_argument(
        "--page-delay-max-ms",
        type=int,
        default=500,
        help="Maximum delay between non-API page requests in milliseconds",
    )
    p.add_argument(
        "--output-format",
        choices=["txt", "pdf", "md"],
        default="txt",
        help="Output file format for problem/tutorial content",
    )
    p.add_argument(
        "--pdf-browser-concurrency",
        type=int,
        default=2,
        help="Concurrent browser PDF render jobs when --output-format pdf",
    )
    p.add_argument(
        "--pdf-wait-until",
        choices=["domcontentloaded", "load", "networkidle"],
        default="domcontentloaded",
        help="Playwright page.goto wait strategy for PDF rendering",
    )
    p.add_argument(
        "--pdf-nav-timeout-ms",
        type=int,
        default=45000,
        help="Navigation timeout for PDF rendering",
    )
    p.add_argument(
        "--pdf-content-timeout-ms",
        type=int,
        default=12000,
        help="Timeout waiting for key content selector before saving PDF",
    )
    p.add_argument(
        "--pdf-settle-ms",
        type=int,
        default=250,
        help="Extra wait after content appears before PDF capture",
    )
    p.add_argument(
        "--pdf-render-retries",
        type=int,
        default=2,
        help="Retries per PDF URL render attempt",
    )
    p.add_argument(
        "--pdf-restart-every",
        type=int,
        default=200,
        help="Restart Playwright browser after this many successful PDF renders",
    )
    p.add_argument(
        "--node-max-old-space-mb",
        type=int,
        default=8192,
        help="Node heap size for Playwright driver (MB)",
    )
    p.add_argument(
        "--retry-base-seconds",
        type=float,
        default=2.0,
        help="Base delay for retry-until-success backoff",
    )
    p.add_argument(
        "--retry-max-seconds",
        type=float,
        default=30.0,
        help="Maximum delay for retry-until-success backoff",
    )
    p.add_argument(
        "--retry-log-every",
        type=int,
        default=5,
        help="Print retry log every N attempts (and on first attempt)",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print sample saved/failed file paths during scraping",
    )
    p.add_argument(
        "--verbose-samples",
        type=int,
        default=20,
        help="Max number of sample saved/failed lines when --verbose is enabled",
    )
    p.add_argument(
        "--no-tutorials",
        dest="save_tutorials",
        action="store_false",
        help="Disable saving contest tutorial/editorial pages",
    )
    p.set_defaults(save_tutorials=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))
