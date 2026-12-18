import argparse
import html
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import requests

WIB = timezone(timedelta(hours=7))

# Urutan jam rilis harian: Cambodia (siang) -> Hongkong Lotto (malam)
DAILY_MARKET_ORDER = [
    ("cmd", "Cambodia", "11:50 WIB"),
    ("bls", "Bullseye", "12:15 WIB"),
    ("sdy_lotto", "Sidney Lotto", "13:50 WIB"),
    ("sdy_pools", "Sidney Pools", "13:50 WIB"),
    ("chn", "China", "15:30 WIB"),
    ("jpn", "Japan", "17:20 WIB"),
    ("sgp", "Singapore", "17:45 WIB"),
    ("twn", "Taiwan", "20:45 WIB"),
    ("hk_pools", "Hongkong Pools", "23:00 WIB"),
    ("hk_lotto", "Hongkong Lotto", "23:00 WIB"),
]


def load_json(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_daily_cycle_date(now_wib: datetime):
    """
    Jendela pengiriman harian: 23:30 WIB s/d 02:00 WIB (toleransi delay cron GitHub).
    - Jam 23:30 - 23:59 -> cycle_date = tanggal hari ini.
    - Jam 00:00 - 02:00 -> cycle_date = tanggal kemarin (tetap 1x kirim untuk siklus 23:30 tsb).
    - Di luar jam itu -> None (belum waktunya kirim harian).
    """
    hm = now_wib.hour * 60 + now_wib.minute
    if hm >= 23 * 60 + 30:
        return now_wib.strftime("%Y-%m-%d")
    if hm <= 2 * 60:
        return (now_wib - timedelta(days=1)).strftime("%Y-%m-%d")
    return None


def next_macau_putaran_label(last_label: str) -> str:
    m = re.search(r"putaran\s*(\d+)", last_label.lower())
    if m:
        p = int(m.group(1))
        nxt = (p % 5) + 1
        return f"Putaran {nxt}"
    return "Putaran Berikutnya"


def format_daily_message(pred_payload: dict, now_wib: datetime) -> str:
    markets = pred_payload.get("markets", {})
    updated = html.escape(str(pred_payload.get("updated_at_wib", now_wib.strftime("%Y-%m-%d %H:%M WIB"))))

    lines = [
        "📊 <b>ANALISA HARIAN HEAVY AI 2D (10 PASARAN)</b>",
        f"🕒 <i>{now_wib.strftime('%d-%m-%Y %H:%M WIB')}</i>",
        "<i>(Ketuk angka 2D / BBFS untuk langsung salin)</i>",
        "━━━━━━━━━━━━━━━━━━━━",
    ]

    count_included = 0
    for m_id, name, sched in DAILY_MARKET_ORDER:
        entry = markets.get(m_id)
        if not entry:
            continue
        count_included += 1
        last4 = html.escape(str(entry.get("based_on_latest", "-")))
        last_lbl = html.escape(str(entry.get("based_on_label", "-")))
        top10 = "*".join(entry.get("top10_2d", []))
        bbfs5 = html.escape(str(entry.get("bbfs5", "-")))
        bm = entry.get("backtest_ensemble", {})
        ex10 = bm.get("top10_hit_rate", 0.0)

        lines.append(
            f"\n<b>{count_included}. {html.escape(name)}</b> ({sched})\n"
            f"├ Result: {last4} ({last_lbl})\n"
            f"├ 2D: <code>{html.escape(top10)}</code>\n"
            f"└ BBFS: <code>{bbfs5}</code>  (OOS {ex10:.1f}%)"
        )

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━━━",
        f"⚙️ <i>Update AI: {updated}</i>",
        "<i>Cek Result di tiap pasaran untuk memastikan sinkronisasi valid.</i>",
    ])
    return "\n".join(lines)


def format_macau_message(entry: dict, now_wib: datetime) -> str:
    last4 = html.escape(str(entry.get("based_on_latest", "-")))
    last_lbl = html.escape(str(entry.get("based_on_label", "-")))
    nxt_p = html.escape(next_macau_putaran_label(str(entry.get("based_on_label", ""))))
    top10 = "*".join(entry.get("top10_2d", []))
    bbfs5 = html.escape(str(entry.get("bbfs5", "-")))
    kep4 = "".join(str(d) for d in entry.get("kepala_top4", []))
    ek4 = "".join(str(d) for d in entry.get("ekor_top4", []))
    bm = entry.get("backtest_ensemble", {})
    ex10 = bm.get("top10_hit_rate", 0.0)
    cnt = entry.get("based_on_count", 0)

    lines = [
        f"🎯 <b>ANALISA TOTO MACAU → {nxt_p}</b>",
        f"🕒 <i>{now_wib.strftime('%d-%m-%Y %H:%M WIB')}</i>",
        "━━━━━━━━━━━━━━━━━━━━",
        f"📌 Result Terakhir: {last4} ({last_lbl})",
        f"📚 Total Riwayat: {cnt} periode",
        "",
        "🔥 <b>Top 10 Line 2D (tap untuk salin):</b>",
        f"<code>{html.escape(top10)}</code>",
        "",
        f"🎲 <b>BBFS 5D:</b> <code>{bbfs5}</code>",
        f"🧭 <b>Kepala / Ekor:</b> {html.escape(kep4)} / {html.escape(ek4)}",
        f"📈 <b>OOS Exact10:</b> {ex10:.1f}%",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    return "\n".join(lines)


def send_telegram_message(bot_token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code == 200 and resp.json().get("ok"):
            return True
        print(f"[TELEGRAM ERROR] chat_id={chat_id} | HTTP {resp.status_code}: {resp.text[:250]}")
        return False
    except Exception as exc:
        print(f"[TELEGRAM EXC] chat_id={chat_id} | {exc}")
        return False


def parse_chat_ids(raw_ids: str):
    out = []
    for part in re.split(r"[\s,;]+", raw_ids or ""):
        p = part.strip()
        if p and p not in out:
            out.append(p)
    return out


def main():
    parser = argparse.ArgumentParser(description="Telegram Notifier untuk Cahyo-Data Heavy AI")
    parser.add_argument("--pred", default="predictions.json", help="Path ke predictions.json")
    parser.add_argument("--state", default="telegram_state.json", help="Path ke telegram_state.json")
    parser.add_argument("--force-daily", action="store_true", help="Paksa kirim rekap 10 pasaran harian sekarang")
    parser.add_argument("--force-macau", action="store_true", help="Paksa kirim analisa Toto Macau sekarang")
    args = parser.parse_args()

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    raw_chat_ids = os.environ.get("TELEGRAM_CHAT_IDS", "").strip()
    extra_group = os.environ.get("TELEGRAM_GROUP_ID", "").strip()
    extra_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    combined_ids = ",".join(x for x in (raw_chat_ids, extra_group, extra_chat) if x)
    chat_ids = parse_chat_ids(combined_ids)

    if not bot_token or not chat_ids:
        print("[SKIP] TELEGRAM_BOT_TOKEN atau ID tujuan (TELEGRAM_GROUP_ID / TELEGRAM_CHAT_ID) belum diisi di GitHub Secrets.")
        return

    pred_payload = load_json(args.pred, None)
    if not pred_payload or not pred_payload.get("markets"):
        print(f"[SKIP] {args.pred} belum tersedia atau kosong.")
        return

    state = load_json(args.state, {})
    now_wib = datetime.now(WIB)
    state_changed = False

    # =========================================================================
    # 1. TOTO MACAU: Event-driven setiap kali ada putaran baru (P1, P2, P3, ...)
    # =========================================================================
    ttm_entry = pred_payload.get("markets", {}).get("ttm")
    if ttm_entry:
        ttm_sig = (
            f"{ttm_entry.get('based_on_count', 0)}|"
            f"{ttm_entry.get('based_on_latest', '')}|"
            f"{ttm_entry.get('based_on_label', '')}"
        )
        last_ttm_sig = state.get("last_macau_sig", "")
        if args.force_macau or (ttm_sig != last_ttm_sig):
            msg_macau = format_macau_message(ttm_entry, now_wib)
            ok_any = False
            for cid in chat_ids:
                if send_telegram_message(bot_token, cid, msg_macau):
                    ok_any = True
                    print(f"[TERKIRIM] Analisa Toto Macau ({ttm_entry.get('based_on_latest')}) -> {cid}")
            if ok_any:
                state["last_macau_sig"] = ttm_sig
                state["last_macau_sent_wib"] = now_wib.strftime("%Y-%m-%d %H:%M:%S WIB")
                state_changed = True
        else:
            print(f"[LEWATI] Toto Macau belum ada putaran baru ({ttm_entry.get('based_on_latest')}).")

    # =========================================================================
    # 2. REKAP HARIAN 10 PASARAN: 1x per hari pada >= 23:30 WIB (Cambodia -> HK Lotto)
    # =========================================================================
    cycle_date = get_daily_cycle_date(now_wib)
    last_daily_date = state.get("last_daily_date", "")

    should_send_daily = args.force_daily or (cycle_date is not None and cycle_date != last_daily_date)
    if should_send_daily:
        msg_daily = format_daily_message(pred_payload, now_wib)
        ok_any = False
        for cid in chat_ids:
            if send_telegram_message(bot_token, cid, msg_daily):
                ok_any = True
                print(f"[TERKIRIM] Analisa Harian 10 Pasaran (siklus {cycle_date or 'manual'}) -> {cid}")
        if ok_any:
            if cycle_date is not None:
                state["last_daily_date"] = cycle_date
            state["last_daily_sent_wib"] = now_wib.strftime("%Y-%m-%d %H:%M:%S WIB")
            state_changed = True
    else:
        print(
            f"[LEWATI] Rekap Harian 23:30 WIB (sekarang {now_wib.strftime('%H:%M WIB')}, "
            f"terakhir kirim siklus: {last_daily_date or '-'})."
        )

    if state_changed:
        save_json(args.state, state)
        print(f"{args.state} diperbarui.")


if __name__ == "__main__":
    main()
