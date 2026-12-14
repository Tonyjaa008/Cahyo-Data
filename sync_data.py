import base64
import json
import os
import re
import threading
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

HOST_FAIL_LOCK = threading.Lock()
HOST_FAIL_COUNTS = {}

MARKETS = [
    {
        "id": "sdy_pools",
        "name": "Sidney Pools",
        "keywords": ["sdy", "sidney", "sydney"],
        "reject_heading": ["lotto", "loto", "sdylt", "hklt", "macau", "singapore", "hongkong"],
        "must_lotto": False,
        "allow_lotto_word": False,
        "newest_bottom": True,
        "urls": [
            "https://datakeluaran7.com/data-sdy/",
            "https://datatogellengkap.info/data-sydney/",
            "https://datakeluaran.org/data-sdy/",
            "https://tabelpaito.com/data-keluaran-sdy/",
            "https://paitowarna4d.com/data-sdy/",
            "https://datatogellengkap.info/data-sdy/",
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
        "urls": [
            "https://datakeluaran7.com/data-sidney-lotto/",
            "https://datatogellengkap.info/data-sydney-lotto/",
            "https://datakeluaran.org/data-sdy-lotto/",
            "https://tabelpaito.com/data-keluaran-sdy-lotto/",
            "https://paitowarna4d.com/data-sdy-lotto/",
            "https://datakeluaran7.com/data-sdy-lotto/",
            "https://datatogellengkap.info/data-sdy-lotto/",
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
        "urls": [
            "https://datakeluaran7.com/data-hongkong-lotto/",
            "https://datatogellengkap.info/data-hongkong-lotto/",
            "https://datakeluaran.org/data-hk-lotto/",
            "https://tabelpaito.com/data-keluaran-hk-lotto/",
            "https://paitowarna4d.com/data-hk-lotto/",
            "https://datakeluaran7.com/data-hk-lotto/",
            "https://datatogellengkap.info/data-hk-lotto/",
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
        "urls": [
            "https://datatogellengkap.info/data-hongkong/",
            "https://datakeluaran7.com/data-hk/",
            "https://datakeluaran.org/data-hk/",
            "https://tabelpaito.com/data-keluaran-hk/",
            "https://paitowarna4d.com/data-hk/",
            "https://datatogellengkap.info/data-hongkong-pools/",
            "https://datakeluaran7.com/data-hk-pools/",
            "https://datakeluaran.org/data-hk-pools/",
            "https://tabelpaito.com/data-keluaran-hk-pools/",
            "https://paitowarna4d.com/data-hk-pools/",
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
        "urls": [
            "https://datakeluaran7.com/data-sgp/",
            "https://datatogellengkap.info/data-sgp/",
            "https://datakeluaran.org/data-sgp/",
            "https://tabelpaito.com/data-keluaran-sgp/",
            "https://paitowarna4d.com/data-sgp/",
            "https://datatogellengkap.info/data-singapore/",
            "https://datakeluaran7.com/data-keluaran-sgp/",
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
        "urls": [
            "https://datatogellengkap.info/data-macau/",
            "https://datakeluaran7.com/data-macau/",
            "https://datakeluaran.org/data-macau/",
            "https://tabelpaito.com/data-keluaran-macau/",
            "https://paitowarna4d.com/data-macau/",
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
        "urls": [
            "https://datatogellengkap.info/data-cambodia-togel/",
            "https://datakeluaran7.com/data-cambodia/",
            "https://datakeluaran.org/data-cambodia/",
            "https://tabelpaito.com/data-keluaran-cambodia/",
            "https://paitowarna4d.com/data-cambodia/",
            "https://datatogellengkap.info/data-cambodia/",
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
        "urls": [
            "https://datakeluaran7.com/data-taiwan/",
            "https://datatogellengkap.info/data-taiwan/",
            "https://datakeluaran.org/data-taiwan/",
            "https://tabelpaito.com/data-keluaran-taiwan/",
            "https://paitowarna4d.com/data-taiwan/",
            "https://datakeluaran7.com/data-taiwan-lotto/",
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
        "urls": [
            "https://datatogellengkap.info/data-china/",
            "https://datakeluaran7.com/data-china/",
            "https://datakeluaran.org/data-china/",
            "https://tabelpaito.com/data-keluaran-china/",
            "https://paitowarna4d.com/data-china/",
            "https://datatogellengkap.info/data-togel-china/",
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
        "urls": [
            "https://datajapanpools.com/",
            "https://datajapan.ink/",
            "https://datalaporan.com/",
            "https://japanloto.asia/",
            "https://livedrawjapan.pro/",
            "https://datatogellengkap.info/data-japan/",
            "https://tabelpaito.com/data-keluaran-japan/",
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
        "urls": [
            "https://datatogellengkap.info/data-bullseye/",
            "https://datakeluaran7.com/data-keluaran-bullseye/",
            "https://datakeluaran.org/data-bullseye/",
            "https://tabelpaito.com/data-keluaran-bullseye/",
            "https://paitowarna4d.com/data-bullseye/",
            "https://datakeluaran7.com/data-bullseye/",
        ],
    },
]


def is_blocked_html(text: str) -> bool:
    if not text or len(text) < 250:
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


def is_host_dead(host: str) -> bool:
    with HOST_FAIL_LOCK:
        return HOST_FAIL_COUNTS.get(host, 0) >= 5


def record_host_timeout(host: str):
    with HOST_FAIL_LOCK:
        HOST_FAIL_COUNTS[host] = HOST_FAIL_COUNTS.get(host, 0) + 1


def record_host_ok(host: str):
    with HOST_FAIL_LOCK:
        HOST_FAIL_COUNTS[host] = 0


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
    host = urllib.parse.urlparse(url).netloc
    if not allow_proxies and is_host_dead(host):
        return None

    ts = int(time.time())
    sep = "&" if "?" in url else "?"
    bust_url = f"{url}{sep}_cb={ts}"

    if cffi_requests is not None:
        try:
            resp = cffi_requests.get(
                bust_url,
                headers=BASE_HEADERS,
                impersonate="chrome124",
                timeout=timeout,
                verify=False,
            )
            if 200 <= resp.status_code < 300 and not is_blocked_html(resp.text):
                record_host_ok(host)
                return resp.text
            if resp.status_code in (400, 404, 405):
                resp2 = cffi_requests.get(
                    url,
                    headers=BASE_HEADERS,
                    impersonate="chrome124",
                    timeout=timeout,
                    verify=False,
                )
                if 200 <= resp2.status_code < 300 and not is_blocked_html(resp2.text):
                    record_host_ok(host)
                    return resp2.text
        except Exception:
            record_host_timeout(host)
    else:
        try:
            resp = requests.get(bust_url, headers=BASE_HEADERS, timeout=timeout, verify=False)
            if 200 <= resp.status_code < 300 and not is_blocked_html(resp.text):
                record_host_ok(host)
                return resp.text
        except Exception:
            record_host_timeout(host)

    if not allow_proxies:
        return None

    encoded_bust = urllib.parse.quote(bust_url, safe="")
    gtrans_fresh = to_google_translate_proxy(bust_url)
    jina_no_cache = {**BASE_HEADERS, "X-No-Cache": "true", "X-Cache-Tolerance": "0"}

    proxy_attempts = [
        ("gtrans", gtrans_fresh, BASE_HEADERS) if gtrans_fresh else None,
        ("jina_html", f"https://r.jina.ai/{bust_url}", {**jina_no_cache, "X-Return-Format": "html"}),
        ("allorigins", f"https://api.allorigins.win/get?url={encoded_bust}", BASE_HEADERS),
    ]
    for item in proxy_attempts:
        if not item:
            continue
        mode, req_url, headers = item
        try:
            resp = requests.get(req_url, headers=headers, timeout=5, verify=False)
            if resp.status_code < 200 or resp.status_code >= 300 or len(resp.text) < 200:
                continue
            if mode == "allorigins":
                data = resp.json()
                contents = str(data.get("contents", ""))
                if contents.startswith("data:") and ";base64," in contents:
                    b64 = contents.split(";base64,", 1)[1].strip()
                    contents = base64.b64decode(b64).decode("utf-8", errors="ignore")
                if not is_blocked_html(contents):
                    return contents
            else:
                if not is_blocked_html(resp.text):
                    return resp.text
        except Exception:
            continue
    return None


def interleave_urls_by_host(urls):
    buckets = {}
    host_order = []
    for u in urls:
        if not u:
            continue
        h = urllib.parse.urlparse(u).netloc or u
        if h not in buckets:
            buckets[h] = []
            host_order.append(h)
        if u not in buckets[h]:
            buckets[h].append(u)

    ordered = []
    idx = 0
    while True:
        added = False
        for h in host_order:
            if idx < len(buckets[h]):
                ordered.append(buckets[h][idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def discover_homepage_links():
    discovered = {m["id"]: [] for m in MARKETS}
    homepages = [
        "https://datatogellengkap.info/",
        "https://datakeluaran7.com/",
        "https://datakeluaran.org/",
    ]

    def fetch_home(h_url):
        return h_url, fetch_raw_html(h_url, timeout=5, allow_proxies=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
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
                href_low = href.lower()
                # Filter hanya pada path URL (bukan teks anchor yang sering memuat kata 'live' atau 'prediksi')
                if any(x in href_low for x in ["45", "metro", "siang", "sore", "pagi", "6d", "live-draw", "livedraw", "prediksi"]):
                    continue

                combined = f"{href_low} {text}"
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
    if "periode" in low and "result" in low:
        return True
    if "tanggal" in low and any(
        w in low for w in ["periode", "result", "keluaran", "hari", "jam", "putaran", "wib", "13:00", "16:00"]
    ):
        return True
    return False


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


def extract_calendar_row(cells, headers, default_year, max_cols, is_macau=False, is_sgp=False):
    valid = []
    row_date = None
    explicit_yr = None
    date_prefix = ""
    yr = default_year
    draw_counter = 0

    for c, raw in enumerate(cells):
        raw_txt = raw.replace("\u00a0", " ").strip()
        if not raw_txt or raw_txt in ("-", "----", "***") or raw_txt.lower() in ("libur", "off"):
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
        if row_date is not None and not is_macau:
            col_label = DAYS_7[row_date.weekday()]
        elif c < len(headers):
            h = headers[c].strip()
            if h and "tanggal" not in h.lower() and "tahun" not in h.lower():
                col_label = h

        if not col_label:
            if is_macau:
                col_label = f"Putaran {draw_counter}"
            elif is_sgp and max_cols == 5:
                col_label = DAYS_5_SGP[c % 5]
            elif max_cols <= 7:
                col_label = DAYS_7[c % 7]
            elif c >= len(cells) - 7:
                col_label = DAYS_7[(c - (len(cells) - 7)) % 7]
            else:
                col_label = DAYS_7[(draw_counter - 1) % 7]

        lbl = f"{col_label} ({date_prefix})" if date_prefix else f"{col_label} ({yr})"
        valid.append((cand, lbl))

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


def matches_forbidden_tail(draws, forbidden_tail):
    if len(forbidden_tail) < 3 or len(draws) < 3:
        return False
    tail3 = [x[0] for x in draws[-3:]]
    if sum(1 for a, b in zip(tail3, forbidden_tail) if a == b) >= 2:
        return True
    tail5 = [x[0] for x in draws[-5:]]
    return sum(1 for x in forbidden_tail if x in tail5) >= 3


def matches_any_forbidden_tail(draws, forbidden_tails):
    if not forbidden_tails:
        return False
    for tail in forbidden_tails:
        if tail and matches_forbidden_tail(draws, tail):
            return True
    return False


def compare_tail_sequences(list_a, list_b, min_consecutive: int = 3):
    """
    Memeriksa apakah deret list_b yang sudah terverifikasi menyambung dengan list_a.
    Memakai kecocokan minimal 3 angka berurutan (fallback 2 hanya jika data < 6)
    agar data tahun lama tidak pernah dianggap nyambung secara kebetulan.
    """
    if len(list_a) < 4 or len(list_b) < 4:
        return False, 0
    k = min_consecutive if (len(list_a) >= 6 and len(list_b) >= 6) else 2
    tail_a = list_a[-220:]
    tail_b = list_b[-30:]
    if len(tail_a) < k or len(tail_b) < k:
        return False, 0

    for b_idx in range(len(tail_b) - k, max(-1, len(tail_b) - 16), -1):
        seq = [tail_b[b_idx + offset][0] for offset in range(k)]
        for a_idx in range(len(tail_a) - k, -1, -1):
            matched = True
            for offset in range(k):
                if tail_a[a_idx + offset][0] != seq[offset]:
                    matched = False
                    break
            if matched:
                rem_a = (len(tail_a) - 1) - (a_idx + k - 1)
                rem_b = (len(tail_b) - 1) - (b_idx + k - 1)
                return True, rem_a - rem_b
    return False, 0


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


def build_chronological_undated(undated_blocks, spec, current_year, existing_entries=None):
    raw_blocks = [b for b in undated_blocks if b["rows"]]
    total_rows = sum(len(b["rows"]) for b in raw_blocks)
    if total_rows < 4:
        return []

    blocks = infer_missing_block_years(raw_blocks, current_year)

    def flatten_blocks(ordered_blocks, reverse_rows_in_block: bool):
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

    candidates = [
        ("orig_asc", flatten_blocks(blocks, False)),
        ("rev_blk_asc_row", flatten_blocks(list(reversed(blocks)), False)),
        ("rev_blk_desc_row", flatten_blocks(list(reversed(blocks)), True)),
        ("orig_desc", flatten_blocks(blocks, True)),
    ]

    known_years = {b["year"] for b in blocks if b["year"] is not None}
    sorted_blocks = None
    if len(known_years) >= 2:
        sorted_blocks = sorted(blocks, key=lambda b: b["year"] or 0)
        candidates.insert(0, ("yr_sorted_asc", flatten_blocks(sorted_blocks, False)))
        candidates.insert(1, ("yr_sorted_desc", flatten_blocks(sorted_blocks, True)))

    if existing_entries and len(existing_entries) >= 10:
        best_match = None
        best_rank = None
        for _, cand in candidates:
            ok, extra = compare_tail_sequences(cand, existing_entries, min_consecutive=3)
            if ok:
                rank = (1 if extra >= 0 else 0, extra, len(cand))
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_match = cand
        if best_match is not None:
            return best_match

    if sorted_blocks is not None:
        newest_rows = sorted_blocks[-1]["rows"]
        if len(newest_rows) >= 2:
            if len(newest_rows[0]) < len(newest_rows[-1]):
                return flatten_blocks(sorted_blocks, True)
            if len(newest_rows[-1]) < len(newest_rows[0]):
                return flatten_blocks(sorted_blocks, False)
        return flatten_blocks(sorted_blocks, not spec["newest_bottom"])

    first_blk = blocks[0]["rows"]
    last_blk = blocks[-1]["rows"]
    if len(blocks) >= 2 and len(first_blk) >= 2 and len(first_blk[-1]) < len(first_blk[0]):
        return flatten_blocks(list(reversed(blocks)), False)
    if len(blocks) >= 2 and len(first_blk) >= 2 and len(first_blk[0]) < len(first_blk[-1]):
        return flatten_blocks(list(reversed(blocks)), True)
    if len(last_blk) >= 2 and len(last_blk[-1]) < len(last_blk[0]):
        return flatten_blocks(blocks, False)

    return flatten_blocks(blocks, False) if spec["newest_bottom"] else flatten_blocks(list(reversed(blocks)), True)


def parse_all_table_draws(raw_content: str, spec: dict, existing_entries=None):
    dated_rows = []
    undated_blocks = []
    vertical_rows = []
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

            title_el = soup.find(["title", "h1"])
            title_txt = title_el.get_text(" ", strip=True).lower() if title_el else ""
            if title_txt:
                if spec["must_lotto"]:
                    if not any(w in title_txt for w in ["lotto", "loto", "hk toto", "toto hk", "hktoto"]):
                        return [], None
                elif not allow_lotto:
                    is_wrong_lotto = (
                        "pools" not in title_txt
                        and any(w in title_txt for w in ["lotto", "loto", "hk toto", "hongkong toto"])
                    )
                    if is_wrong_lotto:
                        return [], None

            for tbl in soup.find_all("table"):
                trs = tbl.find_all("tr")
                # Abaikan tabel widget mini (< 4 baris) seperti Result Hari Ini / widget sidebar
                if len(trs) < 4:
                    continue

                near_heading, table_yr = get_local_title_and_year(tbl)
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

                is_multi_col = max_cols >= 5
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
                    if is_multi_col:
                        rdt, row_yr, items = extract_calendar_row(
                            cell_texts, headers, active_yr, max_cols, is_macau=is_macau, is_sgp=is_sgp
                        )
                        if not items:
                            continue
                        if not is_macau and rdt is not None and len(items) >= 2:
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
                if len(table_dated_rows) >= 2 and table_dated_rows[0][0] > table_dated_rows[-1][0]:
                    table_dated_rows.reverse()
                dated_rows.extend(table_dated_rows)
                if len(table_vertical_rows) >= 2:
                    f_dt, f_p, _ = table_vertical_rows[0]
                    l_dt, l_p, _ = table_vertical_rows[-1]
                    if f_dt and l_dt and f_dt > l_dt:
                        table_vertical_rows.reverse()
                    elif f_p is not None and l_p is not None and f_p > l_p:
                        table_vertical_rows.reverse()
                vertical_rows.extend(table_vertical_rows)
        except Exception:
            pass

    if not dated_rows and not undated_blocks and not vertical_rows:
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
                    else:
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
            low_line = clean.lower()
            if any(w in low_line for w in bad_row_tokens):
                continue
            parts = [p.strip() for p in clean.strip("|").split("|")]
            if not parts:
                continue
            joined = " ".join(parts)
            if is_header_row(joined):
                if len(parts) >= 5:
                    in_multi = True
                    max_cols = len(parts)
                    md_headers = parts
                else:
                    in_multi = False
                continue
            if len(parts) >= 5:
                in_multi = True
                max_cols = max(max_cols, len(parts))
            looks_3col = len(parts) <= 4 and (
                bool(re.search(r"[A-Za-z]{2,6}\s*-\s*\d{3,5}", joined)) or contains_full_date(joined)
            )
            if in_multi and not looks_3col:
                rdt, row_yr, items = extract_calendar_row(
                    parts, md_headers, active_yr, max_cols, is_macau=is_macau, is_sgp=is_sgp
                )
                if not items:
                    continue
                if not is_macau and rdt is not None and len(items) >= 2:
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
        if len(md_dated) >= 2 and md_dated[0][0] > md_dated[-1][0]:
            md_dated.reverse()
        dated_rows.extend(md_dated)
        if len(md_vertical) >= 2:
            f_dt, f_p, _ = md_vertical[0]
            l_dt, l_p, _ = md_vertical[-1]
            if f_dt and l_dt and f_dt > l_dt:
                md_vertical.reverse()
            elif f_p is not None and l_p is not None and f_p > l_p:
                md_vertical.reverse()
        vertical_rows.extend(md_vertical)

    if not dated_rows and not undated_blocks and not vertical_rows and not is_macau:
        uni = extract_universal_rows(raw_content, current_year)
        if len(uni) >= 4:
            undated_blocks.append({"year": None, "rows": uni})

    parsed_modes = []

    if len(dated_rows) >= 4:
        ordered = sorted(dated_rows, key=lambda x: x[0])
        out = []
        max_dt = None
        for rdt, items in ordered:
            if max_dt is None or rdt > max_dt:
                max_dt = rdt
            out.extend(items)
        if len(out) >= 12:
            parsed_modes.append(("dated", out, max_dt))

    undated_out = build_chronological_undated(
        undated_blocks, spec, current_year, existing_entries=existing_entries
    )
    if len(undated_out) >= 12:
        parsed_modes.append(("undated", undated_out, None))

    if len(vertical_rows) >= 6:
        if all(r[0] is not None for r in vertical_rows):
            ordered = sorted(vertical_rows, key=lambda x: x[0])
        elif all(r[1] is not None for r in vertical_rows):
            ordered = sorted(vertical_rows, key=lambda x: x[1])
        else:
            dated_part = [r for r in vertical_rows if r[0] is not None]
            if len(dated_part) >= max(6, len(vertical_rows) // 2):
                ordered = sorted(dated_part, key=lambda x: x[0])
            else:
                ordered = vertical_rows
        v_out = [r[2] for r in ordered]
        if len(v_out) >= 12:
            max_dt = max((r[0] for r in ordered if r[0]), default=None)
            parsed_modes.append(("vertical", v_out, max_dt))

    if not parsed_modes:
        return [], None
    if len(parsed_modes) == 1:
        return parsed_modes[0][1], parsed_modes[0][2]

    if existing_entries and len(existing_entries) >= 10:
        matched = []
        for mode_name, out, dt in parsed_modes:
            ok, extra = compare_tail_sequences(out, existing_entries, min_consecutive=3)
            if ok:
                matched.append((1 if extra >= 0 else 0, extra, len(out), out, dt))
        if matched:
            matched.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            return matched[0][3], matched[0][4]

    parsed_modes.sort(key=lambda x: (len(x[1]), 1 if x[0] == "dated" else 0), reverse=True)
    return parsed_modes[0][1], parsed_modes[0][2]


def stitch_history(long_hist, fresh_tail):
    if len(fresh_tail) < 4:
        return long_hist
    if not long_hist:
        return fresh_tail
    tail_slice = fresh_tail[-220:]
    for i in range(len(tail_slice) - 3, -1, -1):
        a, b, c = tail_slice[i][0], tail_slice[i + 1][0], tail_slice[i + 2][0]
        for j in range(len(long_hist) - 3, max(-1, len(long_hist) - 221), -1):
            if long_hist[j][0] == a and long_hist[j + 1][0] == b and long_hist[j + 2][0] == c:
                stitched = long_hist[:j] + tail_slice[i:]
                if len(stitched) >= len(long_hist):
                    return stitched
                return long_hist
    return fresh_tail if len(fresh_tail) >= len(long_hist) else long_hist


def select_best_consensus(candidates, spec, existing_entries=None):
    if len(candidates) == 1:
        return candidates[0]["draws"], candidates[0]["url"], False

    pool = candidates
    verified_by_majority = False
    if existing_entries and len(existing_entries) >= 30:
        matching_existing = [
            c for c in candidates
            if compare_tail_sequences(c["draws"], existing_entries, min_consecutive=3)[0]
        ]
        if matching_existing:
            pool = matching_existing
            verified_by_majority = True

    if len(pool) >= 2 and not verified_by_majority:
        match_counts = []
        for i, c in enumerate(pool):
            matches = 0
            for j, other in enumerate(pool):
                if i == j:
                    continue
                ok, _ = compare_tail_sequences(c["draws"], other["draws"], min_consecutive=3)
                if ok:
                    matches += 1
            match_counts.append(matches)
        max_matches = max(match_counts)
        if max_matches >= 1:
            verified_by_majority = True
            pool = [c for c, mc in zip(pool, match_counts) if mc == max_matches]

    now = datetime.now()
    is_macau = spec["id"] == "ttm"
    best = pool[0]
    best_score = -1e9

    for i, c in enumerate(pool):
        score = min(len(c["draws"]), 1500) * 0.02
        if not spec["must_lotto"] and "pools" in c["url"].lower():
            score += 60.0
        if c["latest_date"]:
            days_old = abs((now - c["latest_date"]).days)
            if days_old <= 2:
                date_bonus = 500.0 if (is_macau or len(c["draws"]) >= 300) else 80.0
                score += date_bonus - (days_old * 20.0)
            elif days_old > 15:
                score -= 700.0
        if existing_entries and len(existing_entries) >= 10:
            ok_ex, extra_ex = compare_tail_sequences(c["draws"], existing_entries, min_consecutive=3)
            if ok_ex:
                score += 600.0
                if 0 < extra_ex <= 30:
                    score += min(extra_ex, 15) * 450.0
        for j, other in enumerate(pool):
            if i == j:
                continue
            ok, extra = compare_tail_sequences(c["draws"], other["draws"], min_consecutive=3)
            if ok:
                score += 300.0
                if 0 < extra <= 30:
                    score += min(extra, 15) * 450.0
        if score > best_score:
            best_score = score
            best = c

    longest = max(pool, key=lambda x: len(x["draws"]))
    if longest is not best and len(longest["draws"]) > len(best["draws"]) + 25:
        ok, extra = compare_tail_sequences(best["draws"], longest["draws"], min_consecutive=3)
        if ok and extra >= 0:
            return stitch_history(longest["draws"], best["draws"]), best["url"], verified_by_majority
        if ok and extra < 0:
            return longest["draws"], longest["url"], verified_by_majority

    return best["draws"], best["url"], verified_by_majority


def sync_single_market(
    spec,
    discovered_urls,
    existing_entries,
    saved_winner_url="",
    forbidden_tails=None,
    allow_proxies=True,
    pre_candidates=None,
    max_new_url_attempts=None,
):
    forbidden_tails = [t for t in (forbidden_tails or []) if len(t) >= 3]
    if existing_entries:
        if matches_any_forbidden_tail(existing_entries, forbidden_tails):
            existing_entries = []
        elif spec["must_lotto"] and len(existing_entries) > 2000:
            existing_entries = []

    raw_urls = []
    for u in spec["urls"] + discovered_urls.get(spec["id"], []):
        if u and u not in raw_urls:
            raw_urls.append(u)
    if saved_winner_url and saved_winner_url.startswith("http") and saved_winner_url not in raw_urls:
        raw_urls.append(saved_winner_url)

    candidate_urls = interleave_urls_by_host(raw_urls)

    valid_candidates = list(pre_candidates) if pre_candidates else []
    tried_urls = {c["url"] for c in valid_candidates}
    host_valid_counts = {}
    host_fail_counts = {}
    host_has_fresh = set()
    for c in valid_candidates:
        h = urllib.parse.urlparse(c["url"]).netloc
        host_valid_counts[h] = host_valid_counts.get(h, 0) + 1
        if existing_entries and len(existing_entries) >= 10:
            ok_e, ex_e = compare_tail_sequences(c["draws"], existing_entries, min_consecutive=3)
            if ok_e and ex_e > 0:
                host_has_fresh.add(h)

    is_macau = spec["id"] == "ttm"
    new_url_attempts = 0
    diag_notes = []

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

        raw = fetch_raw_html(url, timeout=5, allow_proxies=allow_proxies)
        if not raw:
            host_fail_counts[host] = host_fail_counts.get(host, 0) + 1
            continue
        draws, latest_dt = parse_all_table_draws(raw, spec, existing_entries=existing_entries)
        if len(draws) < 12:
            host_fail_counts[host] = host_fail_counts.get(host, 0) + 1
            diag_notes.append(f"{host}:kosong")
            continue
        if matches_any_forbidden_tail(draws, forbidden_tails):
            host_fail_counts[host] = host_fail_counts.get(host, 0) + 1
            diag_notes.append(f"{host}:silang-skip")
            continue

        valid_candidates.append({"url": url, "draws": draws, "latest_date": latest_dt})
        host_valid_counts[host] = host_valid_counts.get(host, 0) + 1
        diag_notes.append(f"{host}={draws[-1][0]}")

        has_fresh_draw = False
        if existing_entries and len(existing_entries) >= 10:
            ok_e, ex_e = compare_tail_sequences(draws, existing_entries, min_consecutive=3)
            if ok_e and ex_e > 0:
                host_has_fresh.add(host)
            for c in valid_candidates:
                ok_c, ex_c = compare_tail_sequences(c["draws"], existing_entries, min_consecutive=3)
                if ok_c and ex_c > 0:
                    has_fresh_draw = True
                    break
        else:
            has_fresh_draw = True

        distinct_hosts = {urllib.parse.urlparse(c["url"]).netloc for c in valid_candidates}
        if len(distinct_hosts) >= 2 and has_fresh_draw:
            has_pair_match = False
            for i in range(len(valid_candidates)):
                for j in range(i + 1, len(valid_candidates)):
                    if compare_tail_sequences(
                        valid_candidates[i]["draws"],
                        valid_candidates[j]["draws"],
                        min_consecutive=3,
                    )[0]:
                        has_pair_match = True
                        break
                if has_pair_match:
                    break
            max_len = max(len(c["draws"]) for c in valid_candidates)
            if has_pair_match and (is_macau or max_len >= 300):
                break

        if len(distinct_hosts) >= 4:
            break

    if not valid_candidates:
        return existing_entries, "cache", saved_winner_url, False, [], diag_notes

    consensus, winner_url, verified_majority = select_best_consensus(
        valid_candidates, spec, existing_entries=existing_entries
    )
    winner_host = urllib.parse.urlparse(winner_url).netloc or "situs"

    if not existing_entries:
        return consensus, winner_host, winner_url, True, valid_candidates, diag_notes

    if len(existing_entries) < 500 and len(consensus) >= 1000:
        ok_rec, extra_rec = compare_tail_sequences(consensus, existing_entries, min_consecutive=3)
        if ok_rec and extra_rec >= 0:
            return consensus, winner_host, winner_url, True, valid_candidates, diag_notes
        if ok_rec and extra_rec < 0:
            return stitch_history(consensus, existing_entries), winner_host, winner_url, True, valid_candidates, diag_notes

    ok_mem, extra_in_consensus = compare_tail_sequences(consensus, existing_entries, min_consecutive=3)

    if not ok_mem:
        if verified_majority or len(existing_entries) < 30:
            return consensus, winner_host, winner_url, True, valid_candidates, diag_notes
        return existing_entries, f"ditahan ({winner_host})", "", True, valid_candidates, diag_notes

    if extra_in_consensus < 0:
        return existing_entries, f"cache-terbaru ({winner_host})", winner_url, True, valid_candidates, diag_notes

    if extra_in_consensus == 0:
        if len(consensus) > len(existing_entries) + 10:
            return consensus, winner_host, winner_url, True, valid_candidates, diag_notes
        return existing_entries, winner_host, winner_url, True, valid_candidates, diag_notes

    if len(consensus) >= len(existing_entries):
        return consensus, winner_host, winner_url, True, valid_candidates, diag_notes
    return stitch_history(existing_entries, consensus), winner_host, winner_url, True, valid_candidates, diag_notes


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
    existing, old_meta = load_existing_data("data.json")
    now_wib_str = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")

    results = {}
    sources = {}
    winner_urls = {}
    live_ok = {}
    stage1_candidates = {}
    diag_map = {}

    def get_clean_saved_url(m_id: str) -> str:
        meta_item = old_meta.get(m_id, {})
        if str(meta_item.get("source", "")).startswith("ditahan"):
            return ""
        return str(meta_item.get("winner_url", ""))

    def build_forbidden_tails(m_id: str):
        tails = []
        s_tail = [x[0] for x in results.get("sdy_lotto", [])[-3:]]
        h_tail = [x[0] for x in results.get("hk_lotto", [])[-3:]]
        t_tail = [x[0] for x in results.get("ttm", [])[-3:]]
        if m_id == "hk_pools" and len(h_tail) >= 3:
            tails.append(h_tail)
        if m_id == "sdy_pools" and len(s_tail) >= 3:
            tails.append(s_tail)
        if m_id != "ttm" and len(t_tail) >= 3:
            tails.append(t_tail)
        return tails

    priority_ids = ("sdy_lotto", "hk_lotto", "ttm")
    priority_specs = [m for m in MARKETS if m["id"] in priority_ids]

    def worker_priority(spec):
        m_id = spec["id"]
        draws, src, w_url, ok, cands, notes = sync_single_market(
            spec,
            {},
            existing.get(m_id, []),
            saved_winner_url=get_clean_saved_url(m_id),
            allow_proxies=False,
        )
        return m_id, draws, src, w_url, ok, cands, notes

    with ThreadPoolExecutor(max_workers=3) as pool:
        for m_id, draws, src, w_url, ok, cands, notes in pool.map(worker_priority, priority_specs):
            results[m_id] = draws
            sources[m_id] = src
            winner_urls[m_id] = w_url
            live_ok[m_id] = ok
            stage1_candidates[m_id] = cands
            diag_map[m_id] = list(notes)

    other_specs = [m for m in MARKETS if m["id"] not in priority_ids]

    def worker_fast(spec):
        m_id = spec["id"]
        draws, src, w_url, ok, cands, notes = sync_single_market(
            spec,
            {},
            existing.get(m_id, []),
            saved_winner_url=get_clean_saved_url(m_id),
            forbidden_tails=build_forbidden_tails(m_id),
            allow_proxies=False,
        )
        return m_id, draws, src, w_url, ok, cands, notes

    with ThreadPoolExecutor(max_workers=6) as pool:
        for m_id, draws, src, w_url, ok, cands, notes in pool.map(worker_fast, other_specs):
            results[m_id] = draws
            sources[m_id] = src
            winner_urls[m_id] = w_url
            live_ok[m_id] = ok
            stage1_candidates[m_id] = cands
            diag_map[m_id] = list(notes)

    def needs_stage2(spec):
        m_id = spec["id"]
        if not live_ok.get(m_id, False):
            return True
        if str(sources.get(m_id, "")).startswith("ditahan"):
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
        distinct_hosts = {urllib.parse.urlparse(c["url"]).netloc for c in stage1_candidates.get(m_id, [])}
        if not has_new and len(distinct_hosts) < 3:
            return True
        return False

    retry_specs = [m for m in MARKETS if needs_stage2(m)]
    if retry_specs:
        print(f"[RETRY] Cek silang & proxy untuk {len(retry_specs)} pasaran: {[m['id'] for m in retry_specs]}")
        discovered = discover_homepage_links()

        prio_retries = [s for s in retry_specs if s["id"] in priority_ids]
        other_retries = [s for s in retry_specs if s["id"] not in priority_ids]

        def worker_retry(spec):
            m_id = spec["id"]
            pre_cands = stage1_candidates.get(m_id, [])
            max_extra = 4 if pre_cands else 6
            draws, src, w_url, ok, _, notes = sync_single_market(
                spec,
                discovered,
                results.get(m_id) or existing.get(m_id, []),
                saved_winner_url="",
                forbidden_tails=build_forbidden_tails(m_id),
                allow_proxies=True,
                pre_candidates=pre_cands,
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
            with ThreadPoolExecutor(max_workers=4) as pool:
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
            diag_str = f" | cek: {', '.join(notes[:5])}" if notes else ""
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
