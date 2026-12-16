import base64
import json
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests
import urllib3
from bs4 import BeautifulSoup

try:
    from curl_cffi import requests as cffi_requests
except Exception:
    cffi_requests = None

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BOT_VERSION = "v4.0 (Memory-Anchor + Paito 4-Cell + Auto-Iframe + Tail-Repair)"
WIB = timezone(timedelta(hours=7))

DAYS_7 = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
DAYS_5_SGP = ["Senin", "Rabu", "Kamis", "Sabtu", "Minggu"]

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "may": 5,
    "jun": 6, "jul": 7, "agu": 8, "aug": 8, "sep": 9,
    "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12,
}

BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 14; SM-S918B) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8",
    "Cache-Control": "no-cache, no-store, max-age=0, must-revalidate",
    "Pragma": "no-cache",
}

IFRAME_SKIP_DOMAINS = (
    "youtube.com", "youtu.be", "google.com", "googletagmanager.com",
    "doubleclick.net", "googlesyndication.com", "facebook.com",
    "instagram.com", "twitter.com", "t.me", "whatsapp.com",
    "livechat", "tawk.to", "crisp.chat", "disqus.com", "cloudflare.com",
    "recaptcha", "hcaptcha", "histats.com", "statcounter.com",
)

MARKETS = [
    {
        "id": "sdy_pools",
        "name": "Sidney Pools",
        "keywords": ["sdy", "sidney", "sydney"],
        "reject_heading": ["lotto", "loto", "sdylt", "hklt", "macau", "singapore", "hongkong"],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datasdywap.com/",
            "https://datakeluaran7.com/data-sdy/",
            "https://datatogellengkap.info/data-sydney/",
            "https://paitowarna.org/paito-warna-sdy/",
            "https://tabelpaito.com/data-keluaran-sdy/",
            "https://paitowarna4d.com/paito-warna-sydney/",
            "https://paitowarna4d.com/data-sdy/",
            "https://datakeluaran.org/data-sdy/",
            "https://datakeluaran7.com/data-keluaran-sdy/",
        ],
    },
    {
        "id": "sdy_lotto",
        "name": "Sidney Lotto",
        "keywords": ["sdy", "sidney", "sydney"],
        "reject_heading": ["hklt", "macau", "singapore", "hongkong"],
        "must_lotto": True,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datakeluaran7.com/data-sidney-lotto/",
            "https://paitowarna.org/paito-warna-sydney-lotto/",
            "https://tabelpaito.com/data-keluaran-sdy-lotto/",
            "https://paitowarna4d.com/paito-warna-sdy-lotto/",
            "https://datatogellengkap.info/data-sydney-lotto/",
            "https://datakeluaran.org/data-sdy-lotto/",
            "https://paitopaman.com/paito-warna-sydney-lotto/",
            "https://datakeluaran7.com/data-sdy-lotto/",
            "https://paitowarna.org/paito-warna-sdy-lotto/",
            "https://paitowarna4d.com/data-sdy-lotto/",
        ],
    },
    {
        "id": "hk_lotto",
        "name": "Hongkong Lotto",
        "keywords": ["hk", "hongkong"],
        "reject_heading": ["sdylt", "macau", "singapore", "sidney", "sydney"],
        "must_lotto": True,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datakeluaran7.com/data-hongkong-lotto/",
            "https://paitowarna.org/paito-warna-hongkong-lotto/",
            "https://tabelpaito.com/data-keluaran-hk-lotto/",
            "https://paitowarna4d.com/paito-warna-hk-lotto/",
            "https://datatogellengkap.info/data-hongkong-lotto/",
            "https://datakeluaran.org/data-hk-lotto/",
            "https://paitopaman.com/paito-warna-hongkong-lotto/",
            "https://datakeluaran7.com/data-hk-lotto/",
            "https://paitowarna.org/paito-warna-hk-lotto/",
            "https://paitowarna4d.com/data-hk-lotto/",
        ],
    },
    {
        "id": "hk_pools",
        "name": "Hongkong Pools",
        "keywords": ["hk", "hongkong"],
        "reject_heading": [
            "lotto", "loto", "hklt", "hk toto", "toto hk", "hktoto",
            "hongkong toto", "toto hongkong", "sdylt", "macau",
            "singapore", "sidney", "sydney",
        ],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datahkpro.org/",
            "https://datakeluaran7.com/data-hk/",
            "https://paitowarna.org/paito-warna-hk/",
            "https://tabelpaito.com/data-keluaran-hk-pools/",
            "https://paitowarna4d.com/paito-warna-hk/",
            "https://datatogellengkap.info/data-hongkong/",
            "https://datakeluaran.org/data-hk-pools/",
            "https://datakeluaran7.com/data-hk-pools/",
            "https://paitowarna4d.com/data-hk-pools/",
            "https://datatogellengkap.info/data-hongkong-pools/",
        ],
    },
    {
        "id": "sgp",
        "name": "Singapore",
        "keywords": ["sgp", "singapore", "singapura"],
        "reject_heading": [
            "lotto", "loto", "sdylt", "hklt", "macau", "hongkong", "sidney", "sydney"
        ],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 20,
        "urls": [
            "https://drawsgp.com/",
            "https://datakeluaran7.com/data-keluaran-sgp/",
            "https://paitowarna.org/paito-warna-sgp/",
            "https://tabelpaito.com/data-keluaran-sgp/",
            "https://paitowarna4d.com/paito-warna-sgp/",
            "https://datatogellengkap.info/data-sgp/",
            "https://datakeluaran.org/data-sgp/",
            "https://datakeluaran7.com/data-sgp/",
            "https://paitowarna4d.com/data-sgp/",
        ],
    },
    {
        "id": "ttm",
        "name": "Toto Macau",
        "keywords": ["macau", "ttm", "totomacau"],
        "reject_heading": ["sdylt", "hklt", "singapore", "hongkong", "sidney", "sydney"],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": False,
        "max_jump": 60,
        "urls": [
            "https://datatogellengkap.info/data-macau/",
            "https://datakeluaran7.com/data-macau/",
            "https://paitowarna.org/paito-warna-toto-macau/",
            "https://tabelpaito.com/data-keluaran-macau/",
            "https://paitowarna4d.com/data-macau/",
            "https://datakeluaran.org/data-macau/",
        ],
    },
    {
        "id": "cmd",
        "name": "Cambodia",
        "keywords": ["cambodia", "cmd", "kamboja", "magnum"],
        "reject_heading": ["lotto", "sdylt", "hklt", "macau", "singapore"],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datatogellengkap.info/data-cambodia-togel/",
            "https://datakeluaran7.com/data-cambodia/",
            "https://paitowarna.org/paito-warna-cambodia/",
            "https://tabelpaito.com/data-keluaran-cambodia/",
            "https://paitowarna4d.com/paito-warna-cambodia/",
            "https://datakeluaran.org/data-cambodia/",
            "https://paitowarna4d.com/data-cambodia/",
        ],
    },
    {
        "id": "twn",
        "name": "Taiwan",
        "keywords": ["taiwan", "twn"],
        "reject_heading": [
            "sdylt", "hklt", "sgplt", "sdy lotto", "hk lotto",
            "sidney lotto", "hongkong lotto", "macau", "singapore",
        ],
        "must_lotto": False,
        "allow_lotto_word": True,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datakeluaran7.com/data-taiwan/",
            "https://paitowarna.org/paito-warna-taiwan/",
            "https://tabelpaito.com/data-keluaran-taiwan/",
            "https://paitowarna4d.com/paito-warna-taiwan/",
            "https://datatogellengkap.info/data-taiwan/",
            "https://datakeluaran.org/data-taiwan/",
            "https://paitopaman.com/paito-warna-taiwan/",
            "https://datakeluaran7.com/data-taiwan-lotto/",
            "https://paitowarna4d.com/data-taiwan/",
        ],
    },
    {
        "id": "chn",
        "name": "China",
        "keywords": ["china", "chn", "cina"],
        "reject_heading": ["lotto", "sdylt", "hklt", "macau", "singapore"],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datakeluaran7.com/data-china/",
            "https://datatogellengkap.info/data-china/",
            "https://paitowarna.org/paito-warna-china/",
            "https://tabelpaito.com/data-keluaran-china/",
            "https://paitowarna4d.com/paito-warna-china/",
            "https://datakeluaran.org/data-china/",
            "https://paitowarna4d.com/data-china/",
        ],
    },
    {
        "id": "jpn",
        "name": "Japan",
        "keywords": ["japan", "jpn", "jepang"],
        "reject_heading": [
            "sdylt", "hklt", "sgplt", "sdy lotto", "hk lotto",
            "sidney lotto", "hongkong lotto", "macau", "singapore",
        ],
        "must_lotto": False,
        "allow_lotto_word": True,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datajapanpools.com/",
            "https://datalaporan.com/",
            "https://japanloto.asia/",
            "https://paitowarna.org/paito-warna-japan/",
            "https://datatogellengkap.info/data-japan/",
            "https://tabelpaito.com/data-keluaran-japan/",
            "https://paitowarna4d.com/paito-warna-japan/",
        ],
    },
    {
        "id": "bls",
        "name": "Bullseye",
        "keywords": ["bullseye", "bulseye", "bls"],
        "reject_heading": [
            "sdylt", "hklt", "sgplt", "sdy lotto", "hk lotto",
            "sidney lotto", "hongkong lotto", "singapore", "hongkong",
        ],
        "must_lotto": False,
        "allow_lotto_word": True,
        "newest_bottom": True,
        "max_jump": 25,
        "urls": [
            "https://datakeluaran7.com/data-keluaran-bullseye/",
            "https://datatogellengkap.info/data-bullseye/",
            "https://paitowarna.org/paito-warna-bullseye/",
            "https://tabelpaito.com/data-keluaran-bullseye/",
            "https://paitowarna4d.com/paito-warna-bullseye/",
            "https://datakeluaran.org/data-bullseye/",
            "https://datakeluaran7.com/data-bullseye/",
            "https://paitowarna4d.com/data-bullseye/",
        ],
    },
]


def is_blocked_html(text: str) -> bool:
    if not text or len(text) < 220:
        return True
    sample = text[:3500].lower()
    block_markers = [
        "just a moment...",
        "cf-browser-verification",
        "attention required! | cloudflare",
        "enable javascript and cookies to continue",
        "checking your browser before accessing",
        "403 forbidden",
        "404 not found",
        "page not found",
    ]
    return any(m in sample for m in block_markers)


def to_google_translate_proxy(original_url: str):
    try:
        parsed = urllib.parse.urlparse(original_url)
        if not parsed.netloc or "translate.goog" in parsed.netloc:
            return None
        host = parsed.netloc.replace("-", "--").replace(".", "-") + ".translate.goog"
        path = parsed.path or "/"
        q = f"{parsed.query}&" if parsed.query else ""
        return f"https://{host}{path}?{q}_x_tr_sl=en&_x_tr_tl=id&_x_tr_hl=id&_x_tr_pto=wapp"
    except Exception:
        return None


def fetch_raw_html(url: str, timeout: int = 5, allow_proxies: bool = True):
    """Return (html_text_or_None, reason_tag)."""
    ts = int(time.time())
    sep = "&" if "?" in url else "?"
    bust_url = f"{url}{sep}_cb={ts}"
    last_reason = "err"

    if cffi_requests is not None:
        impersonations = ("chrome124", "safari15_5") if allow_proxies else ("chrome124",)
        for imp in impersonations:
            try:
                resp = cffi_requests.get(
                    bust_url,
                    headers=BASE_HEADERS,
                    impersonate=imp,
                    timeout=timeout,
                    verify=False,
                )
                if 200 <= resp.status_code < 300 and not is_blocked_html(resp.text):
                    return resp.text, "ok"
                last_reason = f"http{resp.status_code}"
                if resp.status_code in (400, 404, 405):
                    resp2 = cffi_requests.get(
                        url,
                        headers=BASE_HEADERS,
                        impersonate=imp,
                        timeout=timeout,
                        verify=False,
                    )
                    if 200 <= resp2.status_code < 300 and not is_blocked_html(resp2.text):
                        return resp2.text, "ok"
                    if resp2.status_code == 404:
                        return None, "404"
            except Exception:
                last_reason = "timeout"
    else:
        try:
            resp = requests.get(bust_url, headers=BASE_HEADERS, timeout=timeout, verify=False)
            if 200 <= resp.status_code < 300 and not is_blocked_html(resp.text):
                return resp.text, "ok"
            last_reason = f"http{resp.status_code}"
        except Exception:
            last_reason = "timeout"

    if not allow_proxies:
        return None, last_reason

    encoded_bust = urllib.parse.quote(bust_url, safe="")
    gtrans_fresh = to_google_translate_proxy(bust_url)
    jina_no_cache = {**BASE_HEADERS, "X-No-Cache": "true", "X-Cache-Tolerance": "0"}

    proxy_attempts = [
        ("gtrans", gtrans_fresh, BASE_HEADERS) if gtrans_fresh else None,
        ("jina_html", f"https://r.jina.ai/{bust_url}", {**jina_no_cache, "X-Return-Format": "html"}),
        ("allorigins", f"https://api.allorigins.win/get?url={encoded_bust}", BASE_HEADERS),
        ("codetabs", f"https://api.codetabs.com/v1/proxy?quest={encoded_bust}", BASE_HEADERS),
    ]
    for item in proxy_attempts:
        if not item:
            continue
        mode, req_url, headers = item
        try:
            resp = requests.get(req_url, headers=headers, timeout=6, verify=False)
            if resp.status_code < 200 or resp.status_code >= 300 or len(resp.text) < 200:
                continue
            if mode == "allorigins":
                data = resp.json()
                contents = str(data.get("contents", ""))
                if contents.startswith("data:") and ";base64," in contents:
                    b64 = contents.split(";base64,", 1)[1].strip()
                    contents = base64.b64decode(b64).decode("utf-8", errors="ignore")
                if not is_blocked_html(contents):
                    return contents, f"proxy:{mode}"
            else:
                if not is_blocked_html(resp.text):
                    return resp.text, f"proxy:{mode}"
        except Exception:
            continue
    return None, f"blk({last_reason})"


def extract_iframe_urls(raw_html: str, page_url: str):
    if not raw_html or "<iframe" not in raw_html.lower():
        return []
    found = []
    try:
        soup = BeautifulSoup(raw_html, "lxml")
        for ifr in soup.find_all("iframe"):
            src = (ifr.get("src") or ifr.get("data-src") or ifr.get("data-lazy-src") or "").strip()
            if not src or src.startswith(("about:", "javascript:", "data:")):
                continue
            full = urllib.parse.urljoin(page_url, src)
            if not full.startswith("http"):
                continue
            low = full.lower()
            if any(skip in low for skip in IFRAME_SKIP_DOMAINS):
                continue
            full = re.sub(r"[?&]_cb=\d+", "", full)
            if full not in found and full != page_url:
                found.append(full)
    except Exception:
        pass
    return found[:3]


def interleave_urls_by_host(urls, pin_first=None):
    pinned = []
    rest = []
    for u in urls:
        if not u:
            continue
        if pin_first and u == pin_first and u not in pinned:
            pinned.append(u)
        elif u not in rest:
            rest.append(u)

    buckets = {}
    host_order = []
    for u in rest:
        h = urllib.parse.urlparse(u).netloc or u
        if h not in buckets:
            buckets[h] = []
            host_order.append(h)
        if u not in buckets[h]:
            buckets[h].append(u)

    ordered = list(pinned)
    idx = 0
    while True:
        added = False
        for h in host_order:
            if idx < len(buckets[h]):
                u = buckets[h][idx]
                if u not in ordered:
                    ordered.append(u)
                added = True
        if not added:
            break
        idx += 1
    return ordered


def discover_homepage_links():
    discovered = {m["id"]: [] for m in MARKETS}
    homepages = [
        "https://datakeluaran7.com/",
        "https://datatogellengkap.info/",
        "https://paitowarna.org/",
        "https://tabelpaito.com/",
        "https://paitowarna4d.com/",
        "https://datakeluaran.org/",
    ]

    def fetch_home(h_url):
        html_txt, _ = fetch_raw_html(h_url, timeout=5, allow_proxies=True)
        return h_url, html_txt

    with ThreadPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(fetch_home, homepages))

    for home, raw in pages:
        if not raw:
            continue
        try:
            base = urllib.parse.urlparse(home)
            soup = BeautifulSoup(raw, "lxml")
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                text = a.get_text(" ", strip=True).lower()
                if not href or href.startswith("#") or href.startswith("javascript"):
                    continue
                if "translate.goog" in href:
                    m_u = re.search(r"[?&]u=([^&]+)", href)
                    if m_u:
                        href = urllib.parse.unquote(m_u.group(1))
                    else:
                        u = urllib.parse.urlparse(href)
                        href = f"{base.scheme}://{base.netloc}{u.path}"
                elif href.startswith("/"):
                    href = f"{base.scheme}://{base.netloc}{href}"
                if not href.startswith("http"):
                    continue

                href = re.sub(r"[?&]_cb=\d+", "", href)
                combined = f"{href.lower()} {text}"
                if any(x in combined for x in ["45", "metro", "siang", "sore", "pagi", "6d", "prediksi", "syair", "buku-mimpi", "angkanet-bbfs"]):
                    continue
                if "live" in combined and not any(x in combined for x in ["data", "keluaran", "paito", "result"]):
                    continue

                for spec in MARKETS:
                    if not any(kw in combined for kw in spec["keywords"]):
                        continue
                    has_lotto_or_hktoto = (
                        "lotto" in combined
                        or "loto" in combined
                        or (
                            spec["id"].startswith("hk_")
                            and any(
                                x in combined
                                for x in ["hk-toto", "hktoto", "toto-hk", "hk toto", "hongkong toto"]
                            )
                        )
                    )
                    if spec["must_lotto"]:
                        if not has_lotto_or_hktoto:
                            continue
                    elif not spec.get("allow_lotto_word", False):
                        if has_lotto_or_hktoto:
                            continue

                    lst = discovered[spec["id"]]
                    if href not in lst:
                        if not spec["must_lotto"] and "pools" in combined:
                            lst.insert(0, href)
                        else:
                            lst.append(href)
        except Exception:
            continue
    return discovered


def is_header_row(text: str) -> bool:
    low = text.lower()
    if sum(1 for d in DAYS_7 if d.lower() in low) >= 2:
        return True
    if "sen" in low and "sel" in low and "rab" in low:
        return True
    if "sen" in low and "rab" in low and ("kam" in low or "sab" in low or "min" in low):
        return True
    if "periode" in low and "result" in low:
        return True
    if "as" in low and "kop" in low and "kep" in low:
        return True
    if "tanggal" in low and any(
        w in low for w in ["periode", "result", "keluaran", "hari", "jam", "putaran", "wib", "13:00", "16:00"]
    ):
        return True
    return False


def is_macau_style_header(headers) -> bool:
    joined = " ".join(headers).lower()
    return any(w in joined for w in ["putaran", "13:00", "16:00", "19:00", "22:00", "00:01", "p1", "p2", "p3"])


def contains_full_date(text: str) -> bool:
    return bool(
        re.search(r"\b\d{1,2}[-/]\d{1,2}[-/]202\d\b", text)
        or re.search(r"\b202\d[-/]\d{1,2}[-/]\d{1,2}\b", text)
    )


def try_parse_date(text: str, fallback_year: int):
    m1 = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](202\d)\b", text)
    if m1:
        d, m, y = int(m1.group(1)), int(m1.group(2)), int(m1.group(3))
        if 1 <= m <= 12 and 1 <= d <= 31:
            try:
                return datetime(y, m, d)
            except ValueError:
                pass
    m2 = re.search(r"\b(202\d)[-/](\d{1,2})[-/](\d{1,2})\b", text)
    if m2:
        y, m, d = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
        if 1 <= m <= 12 and 1 <= d <= 31:
            try:
                return datetime(y, m, d)
            except ValueError:
                pass
    m3 = re.search(
        r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|Mei|May|Jun|Jul|Agu|Aug|Sep|Okt|Oct|Nov|Des|Dec)[a-z]*\s*(202\d)?\b",
        text,
        re.IGNORECASE,
    )
    if m3:
        d = int(m3.group(1))
        mon = MONTH_MAP.get(m3.group(2).lower()[:3], 1)
        y = int(m3.group(3)) if m3.group(3) else fallback_year
        try:
            return datetime(y, mon, d)
        except ValueError:
            pass
    return None


def extract_year(text: str):
    ms = re.findall(r"\b(202[0-9])\b", text)
    return int(ms[-1]) if ms else None


def is_year_separator_row(plain_row: str):
    if not plain_row or len(plain_row) > 80 or contains_full_date(plain_row):
        return None
    nums4 = re.findall(r"\b(\d{4})\b", plain_row)
    if not nums4:
        return None
    years = [int(n) for n in nums4 if 2020 <= int(n) <= 2030]
    non_years = [int(n) for n in nums4 if int(n) < 2020 or int(n) > 2030]
    if years and not non_years:
        return years[-1]
    return None


def extract_clean_4d(raw_cell: str):
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", raw_cell)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", " ", s)
    s = re.sub(
        r"\b\d{1,2}\s+(Jan|Feb|Mar|Apr|Mei|May|Jun|Jul|Agu|Aug|Sep|Okt|Oct|Nov|Des|Dec)[a-z]*\s*202\d?\b",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\b\d{1,2}:\d{2}(:\d{2})?\b", " ", s)
    s = re.sub(r"[A-Za-z]{1,7}\s*[-#]\s*\d+", " ", s)
    s = re.sub(r"[^\d\s]", " ", s).strip()
    if not s:
        return None
    if re.match(r"^\d\s+\d\s+\d\s+\d$", s):
        s = re.sub(r"\s+", "", s)
    matches = re.findall(r"\b\d{0,2}(\d{4})\b", s)
    if not matches:
        return None
    for cand in reversed(matches):
        val = int(cand)
        if val < 2020 or val > 2030:
            return cand
    return matches[-1]


def get_local_title_and_year(tbl):
    local_title = ""
    found_year = None

    cap = tbl.find("caption")
    if cap:
        cap_txt = cap.get_text(" ", strip=True)
        if cap_txt:
            local_title = cap_txt
            found_year = extract_year(cap_txt)

    if not local_title:
        prev = tbl.find_previous_sibling()
        steps = 0
        while prev and steps < 2:
            txt = prev.get_text(" ", strip=True)
            if txt and len(txt) < 110:
                local_title = txt
                if found_year is None and not contains_full_date(txt):
                    found_year = extract_year(txt)
                break
            prev = prev.find_previous_sibling()
            steps += 1

    if found_year is None:
        node = tbl
        for _ in range(3):
            if node is None:
                break
            prev = node.find_previous_sibling()
            steps = 0
            while prev and steps < 4:
                txt = prev.get_text(" ", strip=True)
                if txt and len(txt) < 140 and not contains_full_date(txt):
                    y = extract_year(txt)
                    if y:
                        found_year = y
                        return local_title, found_year
                prev = prev.find_previous_sibling()
                steps += 1
            parent = node.parent
            if parent is not None and getattr(parent, "name", None) in ("div", "figure", "section", "article"):
                node = parent
            else:
                break

    return local_title, found_year


def extract_paito_digit_row(cells, default_year, is_macau=False, is_sgp=False):
    """
    Parser khusus tabel Paito Warna di mana 1 angka 4D dipecah menjadi 4 sel <td> terpisah
    (AS | KOP | KEPALA | EKOR), misalnya 28 sel/baris untuk 7 hari atau 20 sel/baris untuk SGP 5 hari.
    """
    row_date = None
    explicit_yr = None
    date_prefix = ""
    yr = default_year

    runs = []
    cur_run = []
    cur_start = -1

    for idx, raw in enumerate(cells):
        txt = raw.replace("\u00a0", " ").strip()
        if re.fullmatch(r"\d", txt):
            if not cur_run:
                cur_start = idx
            cur_run.append(txt)
            continue

        if cur_run:
            runs.append((cur_start, cur_run))
            cur_run = []
            cur_start = -1

        if not txt or txt in ("-", "----", "***", "xxxx", "|"):
            continue
        dt = try_parse_date(txt, default_year)
        if dt and extract_clean_4d(txt) is None:
            row_date = dt
            explicit_yr = dt.year
            date_prefix = txt
            yr = dt.year
            continue
        if idx == 0 and re.fullmatch(r"202\d", txt):
            yr = int(txt)
            explicit_yr = yr

    if cur_run:
        runs.append((cur_start, cur_run))

    draws4d = []
    for start_idx, digits in runs:
        L = len(digits)
        if L < 4:
            continue
        if L % 4 == 0:
            use = digits
        elif start_idx == 0 and (L - 1) % 4 == 0:
            use = digits[1:]
        else:
            use = digits[: (L // 4) * 4]
        for i in range(0, len(use), 4):
            draws4d.append("".join(use[i : i + 4]))

    if not draws4d:
        return None, None, []

    valid = []
    for k, num4d in enumerate(draws4d):
        if is_macau:
            col_label = f"Putaran {k + 1}"
        elif row_date is not None and len(draws4d) == 1:
            col_label = DAYS_7[row_date.weekday()]
        elif is_sgp and len(draws4d) <= 5:
            col_label = DAYS_5_SGP[k % 5]
        else:
            col_label = DAYS_7[k % 7]
        lbl = f"{col_label} ({date_prefix})" if date_prefix else f"{col_label} ({yr})"
        valid.append((num4d, lbl))

    return row_date, explicit_yr, valid


def extract_calendar_row(cells, headers, default_year, max_cols, is_macau=False, is_sgp=False):
    valid = []
    row_date = None
    explicit_yr = None
    date_prefix = ""
    yr = default_year
    draw_counter = 0

    for c, raw in enumerate(cells):
        raw_txt = raw.replace("\u00a0", " ").strip()
        if not raw_txt or raw_txt in ("-", "----", "***", "xxxx") or raw_txt.lower() in ("libur", "off", "tutup"):
            continue

        dt = try_parse_date(raw_txt, default_year)
        if dt and extract_clean_4d(raw_txt) is None:
            row_date = dt
            explicit_yr = dt.year
            date_prefix = raw_txt
            yr = dt.year
            continue

        cand = extract_clean_4d(raw_txt)
        if not cand:
            continue

        val = int(cand)
        if c == 0 and len(cells) > 5 and 2020 <= val <= 2030:
            yr = val
            explicit_yr = val
            continue

        draw_counter += 1
        col_label = ""
        if row_date is not None and not is_macau and len(cells) <= 4:
            col_label = DAYS_7[row_date.weekday()]
        elif c < len(headers):
            h = headers[c].strip()
            if h and "tanggal" not in h.lower() and "tahun" not in h.lower():
                col_label = h

        if not col_label:
            if is_macau:
                col_label = f"Putaran {draw_counter}"
            elif is_sgp and max_cols in (5, 6):
                col_label = DAYS_5_SGP[(draw_counter - 1) % 5]
            elif max_cols <= 7:
                col_label = DAYS_7[c % 7]
            elif c >= len(cells) - 7:
                col_label = DAYS_7[(c - (len(cells) - 7)) % 7]
            else:
                col_label = DAYS_7[(draw_counter - 1) % 7]

        lbl = f"{col_label} ({date_prefix})" if date_prefix else f"{col_label} ({yr})"
        valid.append((cand, lbl))

    # Jika tidak ada sel 4D utuh, otomatis coba parser Paito Warna (1 digit per sel)
    if not valid and len(cells) >= 4:
        return extract_paito_digit_row(cells, default_year, is_macau=is_macau, is_sgp=is_sgp)

    return row_date, explicit_yr, valid


def extract_vertical_row(cells, default_year):
    for c in range(len(cells) - 1, 0, -1):
        num4d = extract_clean_4d(cells[c])
        if num4d:
            meta_parts = [x.strip() for x in cells[:c] if x.strip()][:2]
            meta = " • ".join(meta_parts) if meta_parts else f"Periode ({default_year})"
            dt = try_parse_date(meta, default_year)
            if dt:
                day_name = DAYS_7[dt.weekday()]
                meta = f"{day_name} ({dt.strftime('%d-%m-%Y')})"
            p_m = re.search(r"[-#](\d{3,5})\b", " ".join(meta_parts))
            p_num = int(p_m.group(1)) if p_m else None
            return dt, p_num, (num4d, meta)
    return None


def extract_universal_rows(raw_content: str, default_year: int):
    rows = []
    try:
        soup = BeautifulSoup(raw_content, "lxml")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text("\n")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or len(line) > 140:
                continue
            stripped = re.sub(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", " ", line)
            stripped = re.sub(r"\b\d{1,2}:\d{2}\b", " ", stripped)
            matches = [
                m for m in re.findall(r"\b(\d{4})\b", stripped)
                if int(m) < 2020 or int(m) > 2030
            ]
            if 3 <= len(matches) <= 7:
                rows.append([(n, f"{DAYS_7[i % 7]} ({default_year})") for i, n in enumerate(matches)])
    except Exception:
        pass
    return rows


def matches_forbidden_pool(draws, forbidden_pool):
    if len(forbidden_pool) < 3 or len(draws) < 3:
        return False
    tail3 = [x[0] for x in draws[-3:]]
    tail5 = [x[0] for x in draws[-5:]]
    for i in range(len(forbidden_pool) - 1):
        if (forbidden_pool[i], forbidden_pool[i + 1]) in (
            (tail3[0], tail3[1]),
            (tail3[1], tail3[2]),
        ):
            return True
    fset = set(forbidden_pool[-10:])
    if sum(1 for x in tail3 if x in fset) >= 2 and tail3[-1] in fset:
        return True
    if sum(1 for x in tail5 if x in set(forbidden_pool[-8:])) >= 3:
        return True
    return False


def matches_any_forbidden_pool(draws, forbidden_pools):
    if not forbidden_pools:
        return False
    for pool in forbidden_pools:
        if pool and matches_forbidden_pool(draws, pool):
            return True
    return False


def is_corrupted_non_macau_memory(spec, entries, macau_pool):
    if not entries or spec["id"] == "ttm":
        return False
    if macau_pool and matches_forbidden_pool(entries, macau_pool):
        return True
    if spec["id"] == "sgp" and len(entries) < 500:
        return True
    tail6 = entries[-6:]
    if any("putaran" in lbl.lower() for _, lbl in tail6):
        return True
    dates = []
    for _, lbl in tail6:
        m = re.search(r"\b(\d{1,2}[-/]\d{1,2}[-/]202\d)\b", lbl)
        if m:
            dates.append(m.group(1))
    if len(dates) >= 4 and max(dates.count(d) for d in set(dates)) >= 3:
        return True
    return False


def has_explicit_date_regression(existing_entries, new_draws):
    if not new_draws or not existing_entries:
        return False
    prev_dt = try_parse_date(existing_entries[-1][1], datetime.now(WIB).year)
    if prev_dt is None:
        return False
    for _, lbl in new_draws:
        dt = try_parse_date(lbl, datetime.now(WIB).year)
        if dt is not None and (prev_dt - dt).days > 10:
            return True
    return False


def normalize_new_draw_years(existing_entries, new_draws):
    if not new_draws:
        return new_draws
    curr_yr = datetime.now(WIB).year
    min_yr = curr_yr
    if existing_entries:
        last_yr = extract_year(existing_entries[-1][1])
        if last_yr is not None:
            min_yr = max(last_yr, curr_yr)
    fixed = []
    for num, lbl in new_draws:
        if not contains_full_date(lbl):
            lbl_yr = extract_year(lbl)
            if lbl_yr is not None and lbl_yr < min_yr:
                lbl = re.sub(r"\(202[0-9]\)", f"({min_yr})", lbl)
        fixed.append((num, lbl))
    return fixed


def contains_recent_memory_repeat(new_draws, existing):
    if len(new_draws) < 2 or len(existing) < 4:
        return False
    recent = [x[0] for x in existing[-30:]]
    recent_pairs = {(recent[i], recent[i + 1]) for i in range(len(recent) - 1)}
    new_nums = [x[0] for x in new_draws]
    for i in range(len(new_nums) - 1):
        if (new_nums[i], new_nums[i + 1]) in recent_pairs:
            return True
    return False


def anchor_match_sequence(candidate, existing, max_jump=25):
    if len(candidate) < 4 or len(existing) < 4:
        return None

    ex_nums = [x[0] for x in existing]
    cand_nums = [x[0] for x in candidate]
    ex_len = len(ex_nums)
    cand_len = len(cand_nums)

    max_offset = min(15, ex_len - 3)
    anchor_lengths = (4, 3, 2) if ex_len >= 10 else (3, 2)

    best_exact = None
    best_exact_key = None
    best_repair = None
    best_repair_key = None

    for anchor_len in anchor_lengths:
        if ex_len < anchor_len or cand_len < anchor_len:
            continue
        for offset in range(0, max_offset + 1):
            start_ex = ex_len - offset - anchor_len
            if start_ex < 0:
                break
            anchor = ex_nums[start_ex : start_ex + anchor_len]

            for pos in range(cand_len - anchor_len, -1, -1):
                if cand_nums[pos : pos + anchor_len] != anchor:
                    continue

                rem_ex = offset
                after_anchor_cand = cand_nums[pos + anchor_len :]
                rem_cand = len(after_anchor_cand)

                back_match = 0
                ci = pos - 1
                ei = start_ex - 1
                while ci >= 0 and ei >= 0 and back_match < 100:
                    if cand_nums[ci] == ex_nums[ei]:
                        back_match += 1
                        ci -= 1
                        ei -= 1
                    else:
                        break

                overlap_after = min(rem_ex, rem_cand)
                expected_after = (
                    ex_nums[ex_len - rem_ex : ex_len - rem_ex + overlap_after]
                    if overlap_after > 0
                    else []
                )
                exact_after = (overlap_after == 0) or (after_anchor_cand[:overlap_after] == expected_after)

                if exact_after:
                    new_count = rem_cand - rem_ex
                    if new_count > max_jump:
                        continue
                    new_draws = candidate[pos + anchor_len + rem_ex :] if new_count > 0 else []
                    if new_draws and has_explicit_date_regression(existing, new_draws):
                        continue
                    if new_draws and contains_recent_memory_repeat(new_draws, existing):
                        continue
                    new_draws = normalize_new_draw_years(existing, new_draws)
                    full_match_len = anchor_len + overlap_after + back_match
                    key = (
                        full_match_len,
                        1 if new_count > 0 else (0 if new_count == 0 else -1),
                        -offset,
                        new_count,
                    )
                    if best_exact_key is None or key > best_exact_key:
                        best_exact_key = key
                        best_exact = {
                            "matched": True,
                            "repaired": False,
                            "trim_tail": 0,
                            "anchor_len": anchor_len,
                            "full_match_len": full_match_len,
                            "new_draws": new_draws,
                            "new_count": new_count,
                            "tail_offset": offset,
                            "cand_len": cand_len,
                        }
                elif rem_ex <= 2 and (anchor_len + back_match) >= 10:
                    if rem_cand <= 0 or rem_cand > max_jump + rem_ex:
                        continue
                    repaired_tail = candidate[pos + anchor_len :]
                    if has_explicit_date_regression(existing[:-rem_ex], repaired_tail):
                        continue
                    if contains_recent_memory_repeat(repaired_tail, existing[:-rem_ex]):
                        continue
                    repaired_tail = normalize_new_draw_years(existing[:-rem_ex], repaired_tail)
                    full_match_len = anchor_len + back_match
                    new_count = len(repaired_tail) - rem_ex
                    if new_count < 0:
                        continue
                    key = (full_match_len, new_count, -rem_ex)
                    if best_repair_key is None or key > best_repair_key:
                        best_repair_key = key
                        best_repair = {
                            "matched": True,
                            "repaired": True,
                            "trim_tail": rem_ex,
                            "anchor_len": anchor_len,
                            "full_match_len": full_match_len,
                            "new_draws": repaired_tail,
                            "new_count": max(1, new_count),
                            "tail_offset": offset,
                            "cand_len": cand_len,
                        }

        if best_exact is not None and (best_exact["new_count"] >= 0 or best_exact["full_match_len"] >= 10):
            return best_exact

    if best_repair is not None and (best_exact is None or best_repair["full_match_len"] > best_exact["full_match_len"]):
        return best_repair
    return best_exact


def flatten_year_block_rows(rows, year_val, current_year, reverse_rows=False):
    seq = list(reversed(rows)) if reverse_rows else rows
    total = len(seq)
    out = []
    for idx, row_items in enumerate(seq):
        yr = year_val if year_val is not None else (current_year - ((total - 1 - idx) // 52))
        for num, lbl in row_items:
            out.append((num, re.sub(r"\(202[0-9]\)", f"({yr})", lbl)))
    return out


def infer_missing_block_years(blocks, current_year):
    out = [{"year": b["year"], "rows": b["rows"]} for b in blocks]
    known = [(i, b["year"]) for i, b in enumerate(out) if b["year"] is not None]
    if not known:
        return out

    descending = True
    if len(known) >= 2:
        descending = known[0][1] > known[-1][1]
    elif known[0][0] == 0 and known[0][1] >= current_year:
        descending = True
    elif known[0][0] == len(out) - 1 and known[0][1] >= current_year:
        descending = False

    for i, b in enumerate(out):
        if b["year"] is not None:
            continue
        nearest_idx, nearest_yr = min(known, key=lambda kv: abs(kv[0] - i))
        delta = i - nearest_idx
        est = nearest_yr - delta if descending else nearest_yr + delta
        b["year"] = min(current_year, max(2020, est))
    return out


def build_cold_start_undated(undated_blocks, spec, current_year):
    raw_blocks = [b for b in undated_blocks if b["rows"]]
    if sum(len(b["rows"]) for b in raw_blocks) < 3:
        return []

    blocks = infer_missing_block_years(raw_blocks, current_year)

    def flatten_many(ordered_blocks, reverse_rows_in_block: bool):
        flat_rows = []
        for blk in ordered_blocks:
            rows_seq = list(reversed(blk["rows"])) if reverse_rows_in_block else blk["rows"]
            for r in rows_seq:
                flat_rows.append((blk["year"], r))
        total = len(flat_rows)
        out = []
        for idx, (blk_yr, row_items) in enumerate(flat_rows):
            yr = blk_yr if blk_yr is not None else (current_year - ((total - 1 - idx) // 52))
            for num, lbl in row_items:
                out.append((num, re.sub(r"\(202[0-9]\)", f"({yr})", lbl)))
        return out

    known_years = {b["year"] for b in blocks if b["year"] is not None}
    if len(known_years) >= 2:
        sorted_blocks = sorted(blocks, key=lambda b: b["year"] or 0)
        newest_rows = sorted_blocks[-1]["rows"]
        if len(newest_rows) >= 2:
            if len(newest_rows[0]) < len(newest_rows[-1]):
                return flatten_many(sorted_blocks, True)
            if len(newest_rows[-1]) < len(newest_rows[0]):
                return flatten_many(sorted_blocks, False)
        return flatten_many(sorted_blocks, not spec["newest_bottom"])

    first_blk = blocks[0]["rows"]
    last_blk = blocks[-1]["rows"]
    if len(blocks) >= 2 and len(first_blk) >= 2 and len(first_blk[-1]) < len(first_blk[0]):
        return flatten_many(list(reversed(blocks)), False)
    if len(blocks) >= 2 and len(first_blk) >= 2 and len(first_blk[0]) < len(first_blk[-1]):
        return flatten_many(list(reversed(blocks)), True)
    if len(last_blk) >= 2 and len(last_blk[-1]) < len(last_blk[0]):
        return flatten_many(blocks, False)

    return flatten_many(blocks, False) if spec["newest_bottom"] else flatten_many(list(reversed(blocks)), True)


def extract_all_page_sequences(raw_content: str, spec: dict, use_strict_title_filter: bool = True):
    dated_tables = []
    undated_blocks = []
    vertical_tables = []
    current_year = datetime.now(WIB).year
    is_macau = spec["id"] == "ttm"
    is_sgp = spec["id"] == "sgp"
    allow_lotto = spec.get("allow_lotto_word", False)

    bad_row_tokens = ["sdylt", "hklt", "sgplt", "hktoto"]
    if not spec["must_lotto"] and not allow_lotto:
        bad_row_tokens.extend(["lotto", "loto"])
    if spec["id"] == "sdy_lotto":
        bad_row_tokens = ["hklt", "sgplt", "hktoto"]
    elif spec["id"] == "hk_lotto":
        bad_row_tokens = ["sdylt", "sgplt"]

    strict_cross_tokens = [
        w for w in spec["reject_heading"]
        if w in (
            "sdylt", "hklt", "sgplt", "lotto", "loto",
            "hk toto", "toto hk", "hktoto", "hongkong toto", "toto hongkong",
        )
    ]

    if any(tag in raw_content.lower() for tag in ("<tr", "<td")):
        try:
            soup = BeautifulSoup(raw_content, "lxml")
            for tag in soup(["script", "style", "noscript", "iframe"]):
                tag.decompose()

            if use_strict_title_filter:
                title_el = soup.find(["title", "h1"])
                title_txt = title_el.get_text(" ", strip=True).lower() if title_el else ""
                if title_txt:
                    if spec["must_lotto"]:
                        if not any(w in title_txt for w in ["lotto", "loto", "hk toto", "toto hk", "hktoto"]):
                            return [], []
                    elif not allow_lotto:
                        is_wrong_lotto = (
                            "pools" not in title_txt
                            and any(w in title_txt for w in ["lotto", "loto", "hk toto", "hongkong toto"])
                        )
                        if is_wrong_lotto:
                            return [], []

            for tbl in soup.find_all("table"):
                trs = tbl.find_all("tr")
                if len(trs) < 2:
                    continue

                near_heading, table_yr = get_local_title_and_year(tbl)
                if use_strict_title_filter:
                    near_title = near_heading.lower()
                    if near_title:
                        explicit_pools = not spec["must_lotto"] and "pools" in near_title
                        has_own_kw = any(kw in near_title for kw in spec["keywords"])
                        if not explicit_pools:
                            if has_own_kw:
                                if any(w in near_title for w in strict_cross_tokens):
                                    continue
                            elif any(w in near_title for w in spec["reject_heading"]):
                                continue

                max_cols = 0
                headers = []
                for tr in trs:
                    cells = tr.find_all(["td", "th"])
                    if len(cells) > max_cols:
                        max_cols = len(cells)
                    plain = re.sub(r"\s+", " ", tr.get_text(" ", strip=True)).strip()
                    if not headers and is_header_row(plain):
                        headers = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)).strip() for c in cells]

                if not is_macau and is_macau_style_header(headers):
                    continue

                is_multi_col = max_cols >= 4
                active_yr = table_yr or current_year
                current_block = {"year": table_yr, "rows": []}
                table_dated_rows = []
                table_vertical_rows = []

                for tr in trs:
                    cells = tr.find_all(["td", "th"])
                    if not cells:
                        continue
                    plain_row = re.sub(r"\s+", " ", tr.get_text(" ", strip=True)).strip()
                    if not plain_row:
                        continue

                    if use_strict_title_filter:
                        low_row = plain_row.lower()
                        if any(w in low_row for w in bad_row_tokens):
                            continue

                    sep_yr = is_year_separator_row(plain_row)
                    if sep_yr is not None:
                        if current_block["rows"]:
                            undated_blocks.append(current_block)
                            current_block = {"year": sep_yr, "rows": []}
                        else:
                            current_block["year"] = sep_yr
                        active_yr = sep_yr
                        continue

                    if is_header_row(plain_row):
                        continue

                    cell_texts = [c.get_text(" ", strip=True) for c in cells]
                    if is_multi_col and len(cell_texts) >= 4:
                        rdt, row_yr, items = extract_calendar_row(
                            cell_texts, headers, active_yr, max_cols, is_macau=is_macau, is_sgp=is_sgp
                        )
                        if not items:
                            continue
                        if rdt is not None:
                            table_dated_rows.append((rdt, items))
                        else:
                            if row_yr is not None and current_block["year"] != row_yr:
                                if current_block["rows"]:
                                    undated_blocks.append(current_block)
                                    current_block = {"year": row_yr, "rows": []}
                                else:
                                    current_block["year"] = row_yr
                                active_yr = row_yr
                            current_block["rows"].append(items)
                    elif 2 <= len(cell_texts) <= 4:
                        v = extract_vertical_row(cell_texts, active_yr)
                        if v:
                            table_vertical_rows.append(v)

                if current_block["rows"]:
                    undated_blocks.append(current_block)
                if len(table_dated_rows) >= 3:
                    dated_tables.append(table_dated_rows)
                if len(table_vertical_rows) >= 5:
                    vertical_tables.append(table_vertical_rows)
        except Exception:
            pass

    if not dated_tables and not undated_blocks and not vertical_tables:
        skip_sec = False
        in_multi = False
        max_cols = 7
        md_headers = []
        active_yr = current_year
        md_block = {"year": None, "rows": []}
        md_dated = []
        md_vertical = []

        for line in raw_content.splitlines():
            clean = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", line)
            clean = re.sub(r"https?://\S+", " ", clean).strip()
            if not clean:
                continue
            if "|" not in clean:
                if len(clean) < 85:
                    low = clean.lower()
                    if use_strict_title_filter:
                        exp_pools = not spec["must_lotto"] and "pools" in low
                        has_own = any(kw in low for kw in spec["keywords"])
                        has_bad = (
                            not exp_pools
                            and (
                                any(w in low for w in strict_cross_tokens)
                                if has_own
                                else any(w in low for w in spec["reject_heading"])
                            )
                        )
                        if has_bad or "hari ini" in low:
                            skip_sec = True
                            in_multi = False
                            continue
                        if any(w in low for w in ["data ", "keluaran ", "paito ", "tahun "]):
                            skip_sec = False
                    y = extract_year(clean)
                    if y and not contains_full_date(clean):
                        if md_block["rows"]:
                            undated_blocks.append(md_block)
                            md_block = {"year": y, "rows": []}
                        else:
                            md_block["year"] = y
                        active_yr = y
                continue
            if skip_sec or "---" in clean:
                continue
            if use_strict_title_filter:
                low_line = clean.lower()
                if any(w in low_line for w in bad_row_tokens):
                    continue
            parts = [p.strip() for p in clean.strip("|").split("|")]
            if not parts:
                continue
            joined = " ".join(parts)
            if is_header_row(joined):
                if len(parts) >= 4:
                    in_multi = True
                    max_cols = len(parts)
                    md_headers = parts
                else:
                    in_multi = False
                continue
            if len(parts) >= 4:
                in_multi = True
                max_cols = max(max_cols, len(parts))
            looks_3col = len(parts) <= 4 and (
                bool(re.search(r"[A-Za-z]{2,6}\s*-\s*\d{3,5}", joined)) or contains_full_date(joined)
            )
            if in_multi and not looks_3col:
                if not is_macau and is_macau_style_header(md_headers):
                    continue
                rdt, row_yr, items = extract_calendar_row(
                    parts, md_headers, active_yr, max_cols, is_macau=is_macau, is_sgp=is_sgp
                )
                if not items:
                    continue
                if rdt is not None:
                    md_dated.append((rdt, items))
                else:
                    if row_yr is not None and md_block["year"] != row_yr:
                        if md_block["rows"]:
                            undated_blocks.append(md_block)
                            md_block = {"year": row_yr, "rows": []}
                        else:
                            md_block["year"] = row_yr
                        active_yr = row_yr
                    md_block["rows"].append(items)
            elif 2 <= len(parts) <= 4:
                v = extract_vertical_row(parts, active_yr)
                if v:
                    md_vertical.append(v)

        if md_block["rows"]:
            undated_blocks.append(md_block)
        if len(md_dated) >= 3:
            dated_tables.append(md_dated)
        if len(md_vertical) >= 5:
            vertical_tables.append(md_vertical)

    if not dated_tables and not undated_blocks and not vertical_tables and not is_macau:
        uni = extract_universal_rows(raw_content, current_year)
        if len(uni) >= 3:
            undated_blocks.append({"year": None, "rows": uni})

    anchor_sequences = []

    all_dated = []
    for dt_tbl in dated_tables:
        ordered = sorted(dt_tbl, key=lambda x: x[0])
        seq = []
        max_dt = None
        for rdt, items in ordered:
            if max_dt is None or rdt > max_dt:
                max_dt = rdt
            seq.extend(items)
        if len(seq) >= 4:
            anchor_sequences.append((3, seq, max_dt))
        all_dated.extend(dt_tbl)
    if len(dated_tables) >= 2 and all_dated:
        ordered = sorted(all_dated, key=lambda x: x[0])
        seq = []
        max_dt = None
        for rdt, items in ordered:
            if max_dt is None or rdt > max_dt:
                max_dt = rdt
            seq.extend(items)
        if len(seq) >= 4:
            anchor_sequences.append((3, seq, max_dt))

    inferred_blocks = infer_missing_block_years(undated_blocks, current_year) if undated_blocks else []
    for blk in inferred_blocks:
        if not blk["rows"]:
            continue
        seq_asc = flatten_year_block_rows(blk["rows"], blk["year"], current_year, reverse_rows=False)
        seq_desc = flatten_year_block_rows(blk["rows"], blk["year"], current_year, reverse_rows=True)
        if len(seq_asc) >= 4:
            anchor_sequences.append((3, seq_asc, None))
        if len(seq_desc) >= 4:
            anchor_sequences.append((3, seq_desc, None))

    if len(inferred_blocks) >= 2:
        known_years = {b["year"] for b in inferred_blocks if b["year"] is not None}
        if len(known_years) >= 2:
            sorted_blks = sorted(inferred_blocks, key=lambda b: b["year"] or 0)
            for rev_rows in (False, True):
                merged_sorted = []
                for blk in sorted_blks:
                    merged_sorted.extend(flatten_year_block_rows(blk["rows"], blk["year"], current_year, reverse_rows=rev_rows))
                if len(merged_sorted) >= 4:
                    anchor_sequences.append((2, merged_sorted, None))
        else:
            for rev_blks in (False, True):
                blk_seq = list(reversed(inferred_blocks)) if rev_blks else inferred_blocks
                for rev_rows in (False, True):
                    merged = []
                    for blk in blk_seq:
                        merged.extend(flatten_year_block_rows(blk["rows"], blk["year"], current_year, reverse_rows=rev_rows))
                    if len(merged) >= 4:
                        anchor_sequences.append((1, merged, None))

    all_vert = []
    for v_tbl in vertical_tables:
        raw_seq = [r[2] for r in v_tbl]
        max_dt = max((r[0] for r in v_tbl if r[0]), default=None)
        if len(raw_seq) >= 4:
            anchor_sequences.append((3, raw_seq, max_dt))
            anchor_sequences.append((3, list(reversed(raw_seq)), max_dt))
        if all(r[0] is not None for r in v_tbl):
            s_dt = sorted(v_tbl, key=lambda x: x[0])
            anchor_sequences.append((3, [r[2] for r in s_dt], max_dt))
        all_vert.extend(v_tbl)

    cold_candidates = []
    if len(all_dated) >= 3:
        ordered = sorted(all_dated, key=lambda x: x[0])
        seq = []
        max_dt = None
        for rdt, items in ordered:
            if max_dt is None or rdt > max_dt:
                max_dt = rdt
            seq.extend(items)
        if len(seq) >= 10:
            cold_candidates.append((seq, max_dt))

    cold_undated = build_cold_start_undated(undated_blocks, spec, current_year)
    if len(cold_undated) >= 10:
        cold_candidates.append((cold_undated, None))

    if len(all_vert) >= 5:
        if all(r[0] is not None for r in all_vert):
            ordered = sorted(all_vert, key=lambda x: x[0])
        elif all(r[1] is not None for r in all_vert):
            ordered = sorted(all_vert, key=lambda x: x[1])
        else:
            f_dt, f_p, _ = all_vert[0]
            l_dt, l_p, _ = all_vert[-1]
            rev = (f_dt and l_dt and f_dt > l_dt) or (f_p is not None and l_p is not None and f_p > l_p)
            ordered = list(reversed(all_vert)) if rev else all_vert
        max_dt = max((r[0] for r in ordered if r[0]), default=None)
        v_seq = [r[2] for r in ordered]
        if len(v_seq) >= 10:
            cold_candidates.append((v_seq, max_dt))

    return anchor_sequences, cold_candidates


def resolve_page_with_anchor(raw_content: str, spec: dict, existing_entries=None, forbidden_pools=None):
    forbidden_pools = [p for p in (forbidden_pools or []) if len(p) >= 3]
    has_deep_memory = bool(existing_entries and len(existing_entries) >= 15)
    anchor_seqs, cold_cands = extract_all_page_sequences(
        raw_content, spec, use_strict_title_filter=(not has_deep_memory)
    )
    max_jump = spec.get("max_jump", 25)

    if has_deep_memory:
        best_res = None
        best_rank = None

        for tier, seq, latest_dt in anchor_seqs:
            m = anchor_match_sequence(seq, existing_entries, max_jump=max_jump)
            if not m:
                continue

            new_draws = m["new_draws"]
            base_hist = existing_entries[:-m["trim_tail"]] if m.get("trim_tail", 0) > 0 else existing_entries
            stitched = base_hist + new_draws if new_draws else base_hist
            if new_draws and matches_any_forbidden_pool(stitched, forbidden_pools):
                continue

            is_exact = 0 if m.get("repaired", False) else 1
            has_new_flag = 1 if m["new_count"] > 0 else (0 if m["new_count"] == 0 else -1)
            deep_match = 1 if m["full_match_len"] >= min(8, len(existing_entries)) else 0
            rank = (
                deep_match,
                has_new_flag,
                is_exact,
                tier,
                m["full_match_len"],
                -m["tail_offset"],
                m["new_count"],
                m["cand_len"],
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_res = {
                    "anchored": True,
                    "repaired": m.get("repaired", False),
                    "tier": tier,
                    "draws": stitched,
                    "new_draws": new_draws,
                    "new_count": m["new_count"],
                    "anchor_len": m["anchor_len"],
                    "full_match_len": m["full_match_len"],
                    "latest_date": latest_dt,
                }

        return best_res

    valid_cold = []
    for seq, latest_dt in cold_cands:
        if matches_any_forbidden_pool(seq, forbidden_pools):
            continue
        valid_cold.append((seq, latest_dt))

    if not valid_cold:
        return None
    valid_cold.sort(key=lambda x: len(x[0]), reverse=True)
    seq, latest_dt = valid_cold[0]
    return {
        "anchored": False,
        "repaired": False,
        "tier": 3,
        "draws": seq,
        "new_draws": seq,
        "new_count": len(seq),
        "anchor_len": 0,
        "full_match_len": 0,
        "latest_date": latest_dt,
    }


def sync_single_market(
    spec,
    discovered_urls,
    existing_entries,
    saved_winner_url="",
    forbidden_pools=None,
    macau_pool=None,
    allow_proxies=True,
    pre_candidates=None,
    pre_dead_urls=None,
    max_new_url_attempts=None,
):
    forbidden_pools = [p for p in (forbidden_pools or []) if len(p) >= 3]
    if existing_entries:
        if is_corrupted_non_macau_memory(spec, existing_entries, macau_pool or []):
            print(f"[AUTO-FIX] Memori {spec['name']} terdeteksi korup/bocor ({len(existing_entries)} periode) -> reset & pulihkan bersih.")
            existing_entries = []
        elif matches_any_forbidden_pool(existing_entries, forbidden_pools):
            existing_entries = []
        elif spec["must_lotto"] and len(existing_entries) > 2000:
            existing_entries = []

    raw_urls = []
    for u in spec["urls"] + discovered_urls.get(spec["id"], []):
        if u and u not in raw_urls:
            raw_urls.append(u)
    pin_url = saved_winner_url if (saved_winner_url and saved_winner_url.startswith("http")) else None
    if pin_url and pin_url not in raw_urls:
        raw_urls.insert(0, pin_url)

    candidate_urls = interleave_urls_by_host(raw_urls, pin_first=pin_url)

    valid_candidates = list(pre_candidates) if pre_candidates else []
    dead_urls = set(pre_dead_urls) if pre_dead_urls else set()
    tried_urls = {c["url"] for c in valid_candidates} | dead_urls
    host_valid_counts = {}
    host_fail_counts = {}
    host_has_fresh = set()

    for c in valid_candidates:
        h = urllib.parse.urlparse(c["url"]).netloc
        host_valid_counts[h] = host_valid_counts.get(h, 0) + 1
        if c.get("new_count", 0) > 0:
            host_has_fresh.add(h)

    new_url_attempts = 0
    diag_notes = []
    has_deep_memory = bool(existing_entries and len(existing_entries) >= 15)

    for url in candidate_urls:
        if url in tried_urls:
            continue
        host = urllib.parse.urlparse(url).netloc
        if (
            host in host_has_fresh
            or host_valid_counts.get(host, 0) >= 2
            or host_fail_counts.get(host, 0) >= 2
        ):
            continue
        if max_new_url_attempts is not None and new_url_attempts >= max_new_url_attempts:
            break

        tried_urls.add(url)
        new_url_attempts += 1

        raw, reason = fetch_raw_html(url, timeout=5, allow_proxies=allow_proxies)
        if not raw:
            host_fail_counts[host] = host_fail_counts.get(host, 0) + 1
            if reason == "404":
                dead_urls.add(url)
            if allow_proxies:
                diag_notes.append(f"{host}:{reason}")
            continue

        resolved = resolve_page_with_anchor(
            raw,
            spec,
            existing_entries=existing_entries,
            forbidden_pools=forbidden_pools,
        )
        used_url = url
        used_host = host

        # Ikuti <iframe> jika halaman induk tidak memuat tabel cocok
        if not resolved:
            iframes = extract_iframe_urls(raw, url)
            for ifr_url in iframes:
                if ifr_url in tried_urls:
                    continue
                tried_urls.add(ifr_url)
                ifr_raw, _ = fetch_raw_html(ifr_url, timeout=5, allow_proxies=allow_proxies)
                if not ifr_raw:
                    continue
                ifr_res = resolve_page_with_anchor(
                    ifr_raw,
                    spec,
                    existing_entries=existing_entries,
                    forbidden_pools=forbidden_pools,
                )
                if ifr_res:
                    resolved = ifr_res
                    used_url = ifr_url
                    used_host = urllib.parse.urlparse(ifr_url).netloc or host
                    break

        if not resolved:
            host_fail_counts[host] = host_fail_counts.get(host, 0) + 1
            dead_urls.add(url)
            diag_notes.append(f"{host}:no-anchor" if has_deep_memory else f"{host}:kosong")
            continue

        resolved["url"] = used_url
        resolved["host"] = used_host
        valid_candidates.append(resolved)
        host_valid_counts[used_host] = host_valid_counts.get(used_host, 0) + 1

        nc = resolved["new_count"]
        last4 = resolved["draws"][-1][0]
        if has_deep_memory:
            if resolved.get("repaired"):
                host_has_fresh.add(used_host)
                diag_notes.append(f"{used_host}=repair({last4})")
            elif nc > 0:
                host_has_fresh.add(used_host)
                diag_notes.append(f"{used_host}=+{nc}({last4})")
            elif nc == 0:
                diag_notes.append(f"{used_host}=sama({last4})")
            else:
                diag_notes.append(f"{used_host}=lama({last4})")
        else:
            diag_notes.append(f"{used_host}={last4}({len(resolved['draws'])})")

        if has_deep_memory:
            fresh_cands = [c for c in valid_candidates if c["new_count"] > 0]
            if len(fresh_cands) >= 2:
                sigs = {}
                for fc in fresh_cands:
                    sig = tuple(x[0] for x in fc["new_draws"])
                    sigs.setdefault(sig, set()).add(fc["host"])
                if any(len(hosts) >= 2 for hosts in sigs.values()):
                    break
        distinct_hosts = {c["host"] for c in valid_candidates}
        if len(distinct_hosts) >= 4:
            break

    if not valid_candidates:
        return existing_entries, "cache", saved_winner_url, False, [], dead_urls, diag_notes

    if has_deep_memory:
        fresh_cands = [c for c in valid_candidates if c["new_count"] > 0]
        if fresh_cands:
            sig_hosts = {}
            for fc in fresh_cands:
                sig = tuple(x[0] for x in fc["new_draws"])
                sig_hosts.setdefault(sig, set()).add(fc["host"])

            def score_fresh(fc):
                sig = tuple(x[0] for x in fc["new_draws"])
                consensus_cnt = len(sig_hosts.get(sig, set()))
                return (
                    consensus_cnt,
                    0 if fc.get("repaired") else 1,
                    fc.get("tier", 1),
                    fc.get("full_match_len", 0),
                    fc["new_count"],
                    1 if (not spec["must_lotto"] and "pools" in fc["url"].lower()) else 0,
                )

            winner = max(fresh_cands, key=score_fresh)
            return winner["draws"], winner["host"], winner["url"], True, valid_candidates, dead_urls, diag_notes

        same_cands = [c for c in valid_candidates if c["new_count"] == 0]
        ref = same_cands[0] if same_cands else valid_candidates[0]
        tag_src = ref["host"] if same_cands else f"cache-terbaru ({ref['host']})"
        return existing_entries, tag_src, ref["url"], True, valid_candidates, dead_urls, diag_notes

    winner = max(valid_candidates, key=lambda c: len(c["draws"]))
    return winner["draws"], winner["host"], winner["url"], True, valid_candidates, dead_urls, diag_notes


def load_existing_data(path="data.json"):
    if not os.path.exists(path):
        return {}, {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for m_id, items in raw.get("markets", {}).items():
            parsed = []
            for row in items:
                if "|" in row:
                    num, lbl = row.split("|", 1)
                    if len(num) == 4 and num.isdigit():
                        parsed.append((num, lbl))
            if parsed:
                out[m_id] = parsed
        return out, raw.get("meta", {})
    except Exception:
        return {}, {}


def main():
    print(f"=== CAHYO-DATA BOT {BOT_VERSION} ===")
    existing, old_meta = load_existing_data("data.json")
    now_wib_str = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")

    results = {}
    sources = {}
    winner_urls = {}
    live_ok = {}
    stage1_candidates = {}
    stage1_dead_urls = {}
    diag_map = {}

    def get_clean_saved_url(m_id: str) -> str:
        meta_item = old_meta.get(m_id, {})
        if str(meta_item.get("source", "")).startswith("ditahan"):
            return ""
        return str(meta_item.get("winner_url", ""))

    def get_macau_pool():
        ttm_list = results.get("ttm") or existing.get("ttm") or []
        return [x[0] for x in ttm_list[-30:]]

    def build_forbidden_pools(m_id: str):
        pools = []
        s_pool = [x[0] for x in (results.get("sdy_lotto") or existing.get("sdy_lotto") or [])[-10:]]
        h_pool = [x[0] for x in (results.get("hk_lotto") or existing.get("hk_lotto") or [])[-10:]]
        t_pool = get_macau_pool()
        if m_id == "hk_pools" and len(h_pool) >= 3:
            pools.append(h_pool)
        if m_id == "sdy_pools" and len(s_pool) >= 3:
            pools.append(s_pool)
        if m_id != "ttm" and len(t_pool) >= 3:
            pools.append(t_pool)
        return pools

    priority_ids = ("sdy_lotto", "hk_lotto", "ttm")
    priority_specs = [m for m in MARKETS if m["id"] in priority_ids]

    def worker_priority(spec):
        m_id = spec["id"]
        draws, src, w_url, ok, cands, dead_u, notes = sync_single_market(
            spec,
            {},
            existing.get(m_id, []),
            saved_winner_url=get_clean_saved_url(m_id),
            macau_pool=get_macau_pool() if m_id != "ttm" else [],
            allow_proxies=False,
        )
        return m_id, draws, src, w_url, ok, cands, dead_u, notes

    with ThreadPoolExecutor(max_workers=3) as pool:
        for m_id, draws, src, w_url, ok, cands, dead_u, notes in pool.map(worker_priority, priority_specs):
            results[m_id] = draws
            sources[m_id] = src
            winner_urls[m_id] = w_url
            live_ok[m_id] = ok
            stage1_candidates[m_id] = cands
            stage1_dead_urls[m_id] = dead_u
            diag_map[m_id] = list(notes)

    other_specs = [m for m in MARKETS if m["id"] not in priority_ids]

    def worker_fast(spec):
        m_id = spec["id"]
        draws, src, w_url, ok, cands, dead_u, notes = sync_single_market(
            spec,
            {},
            existing.get(m_id, []),
            saved_winner_url=get_clean_saved_url(m_id),
            forbidden_pools=build_forbidden_pools(m_id),
            macau_pool=get_macau_pool(),
            allow_proxies=False,
        )
        return m_id, draws, src, w_url, ok, cands, dead_u, notes

    with ThreadPoolExecutor(max_workers=6) as pool:
        for m_id, draws, src, w_url, ok, cands, dead_u, notes in pool.map(worker_fast, other_specs):
            results[m_id] = draws
            sources[m_id] = src
            winner_urls[m_id] = w_url
            live_ok[m_id] = ok
            stage1_candidates[m_id] = cands
            stage1_dead_urls[m_id] = dead_u
            diag_map[m_id] = list(notes)

    def needs_stage2(spec):
        m_id = spec["id"]
        if not live_ok.get(m_id, False):
            return True
        if m_id == "sgp" and len(results.get("sgp", [])) < 500:
            return True
        prev_draws = existing.get(m_id) or []
        curr_draws = results.get(m_id) or []
        has_new = bool(curr_draws) and (
            not prev_draws
            or curr_draws[-1][0] != prev_draws[-1][0]
            or len(curr_draws) != len(prev_draws)
        )
        distinct_hosts = {c["host"] for c in stage1_candidates.get(m_id, [])}
        if not has_new and len(distinct_hosts) < 2:
            return True
        return False

    retry_specs = [m for m in MARKETS if needs_stage2(m)]
    if retry_specs:
        print(f"[RETRY] Cek silang Paito & proxy untuk {len(retry_specs)} pasaran: {[m['id'] for m in retry_specs]}")
        discovered = discover_homepage_links()

        prio_retries = [s for s in retry_specs if s["id"] in priority_ids]
        other_retries = [s for s in retry_specs if s["id"] not in priority_ids]

        def worker_retry(spec):
            m_id = spec["id"]
            pre_cands = stage1_candidates.get(m_id, [])
            pre_dead = stage1_dead_urls.get(m_id, set())
            max_extra = 5 if pre_cands else 8
            draws, src, w_url, ok, _, _, notes = sync_single_market(
                spec,
                discovered,
                results.get(m_id) or existing.get(m_id, []),
                saved_winner_url="",
                forbidden_pools=build_forbidden_pools(m_id),
                macau_pool=get_macau_pool() if m_id != "ttm" else [],
                allow_proxies=True,
                pre_candidates=pre_cands,
                pre_dead_urls=pre_dead,
                max_new_url_attempts=max_extra,
            )
            return m_id, draws, src, w_url, ok, notes

        if prio_retries:
            with ThreadPoolExecutor(max_workers=3) as pool:
                for m_id, draws, src, w_url, ok, notes in pool.map(worker_retry, prio_retries):
                    diag_map.setdefault(m_id, []).extend(notes)
                    if ok or not results.get(m_id):
                        results[m_id] = draws
                        sources[m_id] = src
                        winner_urls[m_id] = w_url
                        live_ok[m_id] = ok

        if other_retries:
            with ThreadPoolExecutor(max_workers=5) as pool:
                for m_id, draws, src, w_url, ok, notes in pool.map(worker_retry, other_retries):
                    diag_map.setdefault(m_id, []).extend(notes)
                    if ok or not results.get(m_id):
                        results[m_id] = draws
                        sources[m_id] = src
                        winner_urls[m_id] = w_url
                        live_ok[m_id] = ok

    serialized_markets = {}
    new_meta = {}
    ok_live_count = 0
    changed_count = 0

    for spec in MARKETS:
        m_id = spec["id"]
        draws = results.get(m_id) or existing.get(m_id) or []
        prev_draws = existing.get(m_id) or []
        is_live = live_ok.get(m_id, False)
        if is_live:
            ok_live_count += 1

        if draws:
            serialized_markets[m_id] = [f"{num}|{lbl}" for num, lbl in draws]
            src = sources.get(m_id, "-")
            w_url = winner_urls.get(m_id, "")
            prev_last = prev_draws[-1][0] if prev_draws else ""
            curr_last = draws[-1][0]
            has_new = (curr_last != prev_last) or (len(draws) != len(prev_draws))
            if has_new:
                changed_count += 1

            prev_changed = old_meta.get(m_id, {}).get("changed_at_wib", now_wib_str)
            tag = "BARU" if has_new else ("LIVE" if is_live else "CACHE")
            new_meta[m_id] = {
                "latest": curr_last,
                "label": draws[-1][1],
                "count": len(draws),
                "source": src,
                "winner_url": w_url,
                "checked_at_wib": now_wib_str,
                "changed_at_wib": now_wib_str if has_new else prev_changed,
                "status": tag,
            }
            notes = diag_map.get(m_id, [])
            diag_str = f" | cek: {', '.join(notes[:6])}" if notes else ""
            print(f"[{tag}] {spec['name']}: {len(draws)} periode | Terbaru: {curr_last} ({draws[-1][1]}) [{src}]{diag_str}")
        else:
            print(f"[GAGAL] {spec['name']}: belum ada data")

    print(f"Ringkasan: {ok_live_count}/{len(MARKETS)} pasaran berhasil sinkron live | {changed_count} pasaran berubah.")

    old_serialized = {
        m_id: [f"{num}|{lbl}" for num, lbl in draws]
        for m_id, draws in existing.items()
    }

    if serialized_markets == old_serialized and os.path.exists("data.json"):
        print("Tidak ada keluaran baru. Melewati commit.")
        return

    payload = {
        "version": 2,
        "updated_at_wib": now_wib_str,
        "updated_ts": int(time.time()),
        "meta": new_meta,
        "markets": serialized_markets,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"data.json berhasil diperbarui pada {now_wib_str}")


if __name__ == "__main__":
    main()
