import argparse
import html
import json
import os
import re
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

# Toto Macau 6 Putaran Harian
MACAU_SLOTS = {
    1: "Putaran 1 (00:00 WIB)",
    2: "Putaran 2 (13:00 WIB)",
    3: "Putaran 3 (16:00 WIB)",
    4: "Putaran 4 (19:00 WIB)",
    5: "Putaran 5 (22:00 WIB)",
    6: "Putaran 6 (23:00 WIB)",
}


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
    - Di luar jam itu -> None.
    """
    hm = now_wib.hour * 60 + now_wib.minute
    if hm >= 23 * 60 + 30:
        return now_wib.strftime("%Y-%m-%d")
    if hm <= 2 * 60:
        return (now_wib - timedelta(days=1)).strftime("%Y-%m-%d")
    return None


def next_macau_putaran_label(last_label: str) -> str:
    low = last_label.lower()
    m = re.search(r"putaran\s*(\d+)", low)
    if m:
        p = int(m.group(1))
        if 1 <= p <= 6:
            return MACAU_SLOTS[(p % 6) + 1]
    for jam, cur_p in (
        ("00:00", 1), ("00:01", 1),
        ("13:00", 2), ("16:00", 3),
        ("19:00", 4), ("22:00", 5), ("23:00", 6),
    ):
        if jam in low:
            return MACAU_SLOTS[(cur_p % 6) + 1]
    return "Putaran Berikutnya"


# =============================================================================
# EVALUASI HASIL ANALISA SEBELUMNYA (2D + COLOK BEBAS + BBFS 4D/3D NON-KEMBAR)
# =============================================================================
def evaluate_prev_prediction(prev_pred: dict, actual_4d: str) -> dict:
    """
    Menilai analisa sebelumnya terhadap angka keluaran aktual `actual_4d`:
    - 2D: 2 digit belakang (`actual_4d[2:4]`) ada di `top10_2d`.
    - Colok Bebas (CB): digit `cb_digit` muncul di salah satu dari 4 digit `actual_4d`.
    - BBFS 4D: semua 4 digit `actual_4d` UNIK (tanpa kembar) DAN seluruhnya ada di `bbfs5`.
    - BBFS 3D: jika bukan 4D, semua 3 digit belakang (`actual_4d[1:4]`) UNIK (tanpa kembar)
      DAN seluruhnya ada di `bbfs5`. Angka kembar (misal 1335, 1377) TIDAK dihitung.
    """
    actual_4d = str(actual_4d).strip()
    if len(actual_4d) != 4 or not actual_4d.isdigit():
        return {"valid": False}

    actual_2d = actual_4d[2:4]
    actual_3d = actual_4d[1:4]

    top10_2d = [str(x).zfill(2) for x in prev_pred.get("top10_2d", [])]
    bbfs5 = str(prev_pred.get("bbfs5", "")).strip()
    cb_digit = str(prev_pred.get("cb_digit", "")).strip()
    cb_grade = str(prev_pred.get("cb_grade", "")).strip()

    # 1. Evaluasi 2D
    hit_2d = actual_2d in top10_2d

    # 2. Evaluasi Colok Bebas (1 digit bebas di mana pun pada 4D)
    cb_count = actual_4d.count(cb_digit) if (len(cb_digit) == 1 and cb_digit.isdigit()) else 0
    hit_cb = cb_count > 0

    # 3. Evaluasi BBFS 4D / 3D (Strict Non-Twin: dilarang angka kembar/berulang)
    bbfs_set = set(bbfs5)
    has_twin_4d = len(set(actual_4d)) < 4
    has_twin_3d = len(set(actual_3d)) < 3

    hit_bbfs_4d = (not has_twin_4d) and len(bbfs_set) >= 4 and set(actual_4d).issubset(bbfs_set)
    hit_bbfs_3d = (
        (not hit_bbfs_4d)
        and (not has_twin_3d)
        and len(bbfs_set) >= 3
        and set(actual_3d).issubset(bbfs_set)
    )

    tags = []
    if hit_2d:
        tags.append(f"✅ 2D ({actual_2d})")
    if hit_cb:
        mult = f" x{cb_count}" if cb_count > 1 else ""
        tags.append(f"✅ CB ({cb_digit}{mult})")
    if hit_bbfs_4d:
        tags.append(f"🏆 BBFS 4D ({actual_4d})")
    elif hit_bbfs_3d:
        tags.append(f"✅ BBFS 3D ({actual_3d})")

    if not tags:
        note_twin = " [Result Kembar]" if (has_twin_3d and set(actual_3d).issubset(bbfs_set)) else ""
        summary_text = f"❌ Zonk{note_twin}"
    else:
        summary_text = " | ".join(tags)

    return {
        "valid": True,
        "actual_4d": actual_4d,
        "actual_2d": actual_2d,
        "hit_2d": hit_2d,
        "hit_cb": hit_cb,
        "cb_digit": cb_digit,
        "cb_grade": cb_grade,
        "cb_count": cb_count,
        "hit_bbfs_4d": hit_bbfs_4d,
        "hit_bbfs_3d": hit_bbfs_3d,
        "summary_text": summary_text,
    }


def resolve_actual_draw_for_prev(m_id: str, prev_pred: dict, curr_entry: dict, data_markets: dict):
    if not prev_pred:
        return None, "awal"

    prev_cnt = int(prev_pred.get("based_on_count", 0))
    prev_last = str(prev_pred.get("based_on_latest", "")).strip()
    curr_cnt = int(curr_entry.get("based_on_count", 0))
    curr_last = str(curr_entry.get("based_on_latest", "")).strip()

    if curr_cnt <= prev_cnt and curr_last == prev_last:
        return None, "belum_keluar"

    raw_draws = data_markets.get(m_id, []) if data_markets else []
    if prev_cnt > 0 and prev_cnt < len(raw_draws):
        target_row = raw_draws[prev_cnt]
        num4 = target_row.split("|", 1)[0].strip()
        if len(num4) == 4 and num4.isdigit():
            return num4, "ok"

    return curr_last, "ok"


def build_pred_snapshot(entry: dict) -> dict:
    cb = entry.get("colok_bebas", {}) or {}
    return {
        "based_on_count": int(entry.get("based_on_count", 0)),
        "based_on_latest": str(entry.get("based_on_latest", "")),
        "based_on_label": str(entry.get("based_on_label", "")),
        "top10_2d": list(entry.get("top10_2d", [])),
        "bbfs5": str(entry.get("bbfs5", "")),
        "cb_digit": str(cb.get("digit", "")),
        "cb_grade": str(cb.get("grade", "")),
    }


def format_daily_message(pred_payload: dict, prev_preds_map: dict, data_markets: dict, now_wib: datetime) -> str:
    markets = pred_payload.get("markets", {})
    updated = html.escape(str(pred_payload.get("updated_at_wib", now_wib.strftime("%Y-%m-%d %H:%M WIB"))))

    eval_rows = []
    tot_eval = 0
    tot_2d = 0
    tot_cb = 0
    tot_bbfs4 = 0
    tot_bbfs3 = 0

    for m_id, name, sched in DAILY_MARKET_ORDER:
        entry = markets.get(m_id)
        if not entry:
            continue
        prev_p = prev_preds_map.get(m_id)
        actual_4d, status = resolve_actual_draw_for_prev(m_id, prev_p, entry, data_markets)
        ev = None
        if status == "ok" and actual_4d:
            ev = evaluate_prev_prediction(prev_p, actual_4d)
            if ev.get("valid"):
                tot_eval += 1
                tot_2d += int(ev["hit_2d"])
                tot_cb += int(ev["hit_cb"])
                tot_bbfs4 += int(ev["hit_bbfs_4d"])
                tot_bbfs3 += int(ev["hit_bbfs_3d"])
        eval_rows.append((m_id, name, sched, entry, status, ev))

    lines = [
        "📊 <b>ANALISA HARIAN HEAVY AI (10 PASARAN)</b>",
        f"🕒 <i>{now_wib.strftime('%d-%m-%Y %H:%M WIB')}</i>",
        "<i>(Tap angka 2D / BBFS / CB untuk langsung salin)</i>",
    ]

    if tot_eval > 0:
        bbfs_tot = tot_bbfs4 + tot_bbfs3
        bbfs_detail = f"{tot_bbfs4}x 4D, {tot_bbfs3}x 3D" if bbfs_tot > 0 else "0"
        lines.append(
            f"📋 <b>Rekap Analisa Sebelumnya ({tot_eval} pasaran):</b>\n"
            f"• 2D: <b>{tot_2d}/{tot_eval}</b> | CB: <b>{tot_cb}/{tot_eval}</b> | BBFS (Non-Kembar): <b>{bbfs_detail}</b>"
        )

    lines.append("━━━━━━━━━━━━━━━━━━━━")

    for idx, (m_id, name, sched, entry, status, ev) in enumerate(eval_rows, start=1):
        last4 = html.escape(str(entry.get("based_on_latest", "-")))
        last_lbl = html.escape(str(entry.get("based_on_label", "-")))
        top10 = "*".join(entry.get("top10_2d", []))
        bbfs5 = html.escape(str(entry.get("bbfs5", "-")))

        cb = entry.get("colok_bebas", {}) or {}
        cb_d = html.escape(str(cb.get("digit", "-")))
        cb_g = html.escape(str(cb.get("grade", "-")))
        cb_p = cb.get("prob_pct", 0.0)
        cb_c = cb.get("consensus", 0)

        if status == "ok" and ev and ev.get("valid"):
            eval_line = f"├ Eval ({ev['actual_4d']}): {ev['summary_text']}\n"
        elif status == "belum_keluar":
            eval_line = "├ Eval: ⏸ Belum ada result baru (libur/tunggu)\n"
        else:
            eval_line = "├ Eval: 🆕 Siklus awal (dinilai besok)\n"

        lines.append(
            f"\n<b>{idx}. {html.escape(name)}</b> ({sched})\n"
            f"├ Result: {last4} ({last_lbl})\n"
            f"{eval_line}"
            f"├ 2D: <code>{html.escape(top10)}</code>\n"
            f"├ BBFS: <code>{bbfs5}</code>\n"
            f"└ CB: <code>{cb_d}</code> (Grade {cb_g} • {cb_p:.1f}% • {cb_c}/6 pilar)"
        )

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━━━",
        f"⚙️ <i>Update AI: {updated}</i>",
        "<i>BBFS 4D/3D hanya dihitung jika result tanpa angka kembar.</i>",
    ])
    return "\n".join(lines)


def format_macau_message(entry: dict, prev_pred: dict, data_markets: dict, now_wib: datetime) -> str:
    last4 = html.escape(str(entry.get("based_on_latest", "-")))
    last_lbl = html.escape(str(entry.get("based_on_label", "-")))
    nxt_p = html.escape(next_macau_putaran_label(str(entry.get("based_on_label", ""))))
    top10 = "*".join(entry.get("top10_2d", []))
    bbfs5 = html.escape(str(entry.get("bbfs5", "-")))
    kep4 = "".join(str(d) for d in entry.get("kepala_top4", []))
    ek4 = "".join(str(d) for d in entry.get("ekor_top4", []))
    bm = entry.get("backtest_ensemble", {})
    bc = entry.get("backtest_cb", {})
    cnt = entry.get("based_on_count", 0)

    cb = entry.get("colok_bebas", {}) or {}
    cb_d = html.escape(str(cb.get("digit", "-")))
    cb_g = html.escape(str(cb.get("grade", "-")))
    cb_p = cb.get("prob_pct", 0.0)
    cb_c = cb.get("consensus", 0)

    actual_4d, status = resolve_actual_draw_for_prev("ttm", prev_pred, entry, data_markets)
    if status == "ok" and actual_4d:
        ev = evaluate_prev_prediction(prev_pred, actual_4d)
        prev_cb_lbl = f"CB={prev_pred.get('cb_digit', '-')}, BBFS={prev_pred.get('bbfs5', '-')}"
        eval_block = (
            f"📋 <b>Evaluasi Putaran Sebelumnya (Result {actual_4d}):</b>\n"
            f"   {ev['summary_text']}\n"
            f"   <i>(Acuan lalu: {html.escape(prev_cb_lbl)})</i>\n"
        )
    elif status == "belum_keluar":
        eval_block = "📋 <b>Evaluasi:</b> ⏸ Belum ada putaran baru sejak pengiriman terakhir.\n"
    else:
        eval_block = "📋 <b>Evaluasi:</b> 🆕 Siklus awal (dinilai di putaran berikutnya).\n"

    lines = [
        f"🎯 <b>ANALISA TOTO MACAU → {nxt_p}</b>",
        f"🕒 <i>{now_wib.strftime('%d-%m-%Y %H:%M WIB')}</i>",
        "━━━━━━━━━━━━━━━━━━━━",
        f"📌 Result Terakhir: {last4} ({last_lbl})",
        f"📚 Total Riwayat: {cnt} periode",
        "",
        eval_block.rstrip(),
        "━━━━━━━━━━━━━━━━━━━━",
        "🔥 <b>Top 10 Line 2D (tap untuk salin):</b>",
        f"<code>{html.escape(top10)}</code>",
        "",
        f"🎲 <b>BBFS 5D:</b> <code>{bbfs5}</code>",
        f"🎯 <b>Colok Bebas (1 Digit):</b> <code>{cb_d}</code> (Grade {cb_g} • {cb_p:.1f}% • {cb_c}/6 pilar)",
        f"🧭 <b>Kepala / Ekor:</b> {html.escape(kep4)} / {html.escape(ek4)}",
        f"📈 <b>OOS 2D / CB:</b> {bm.get('top10_hit_rate', 0.0):.1f}% / {bc.get('precision_at_1', 0.0):.1f}%",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    return "\n".join(lines)


def split_telegram_text(text: str, max_len: int = 3950):
    if len(text) <= max_len:
        return [text]
    chunks = []
    cur = []
    cur_len = 0
    for block in text.split("\n\n"):
        add_len = len(block) + (2 if cur else 0)
        if cur and cur_len + add_len > max_len:
            chunks.append("\n\n".join(cur))
            cur = [block]
            cur_len = len(block)
        else:
            cur.append(block)
            cur_len += add_len
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def send_telegram_message(bot_token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    all_ok = True
    for part in split_telegram_text(text):
        payload = {
            "chat_id": chat_id,
            "text": part,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if not (resp.status_code == 200 and resp.json().get("ok")):
                print(f"[TELEGRAM ERROR] chat_id={chat_id} | HTTP {resp.status_code}: {resp.text[:250]}")
                all_ok = False
        except Exception as exc:
            print(f"[TELEGRAM EXC] chat_id={chat_id} | {exc}")
            all_ok = False
    return all_ok


def parse_chat_ids(raw_ids: str):
    out = []
    for part in re.split(r"[\s,;]+", raw_ids or ""):
        p = part.strip()
        if p and p not in out:
            out.append(p)
    return out


def main():
    parser = argparse.ArgumentParser(description="Telegram Notifier v2.0 (2D + Colok Bebas + Evaluasi Otomatis)")
    parser.add_argument("--pred", default="predictions.json", help="Path ke predictions.json")
    parser.add_argument("--data", default="data.json", help="Path ke data.json (untuk verifikasi urutan result)")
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

    data_payload = load_json(args.data, {}) or {}
    data_markets = data_payload.get("markets", {})

    state = load_json(args.state, {})
    prev_preds_map = state.get("last_sent_preds", {})
    if not isinstance(prev_preds_map, dict):
        prev_preds_map = {}

    now_wib = datetime.now(WIB)
    state_changed = False

    # =========================================================================
    # 1. TOTO MACAU (6 PUTARAN/HARI): Kirim otomatis setiap ada putaran baru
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
            prev_ttm = prev_preds_map.get("ttm")
            msg_macau = format_macau_message(ttm_entry, prev_ttm, data_markets, now_wib)
            ok_any = False
            for cid in chat_ids:
                if send_telegram_message(bot_token, cid, msg_macau):
                    ok_any = True
                    print(f"[TERKIRIM] Analisa Toto Macau ({ttm_entry.get('based_on_latest')}) -> {cid}")
            if ok_any:
                state["last_macau_sig"] = ttm_sig
                state["last_macau_sent_wib"] = now_wib.strftime("%Y-%m-%d %H:%M:%S WIB")
                prev_preds_map["ttm"] = build_pred_snapshot(ttm_entry)
                state["last_sent_preds"] = prev_preds_map
                state_changed = True
        else:
            print(f"[LEWATI] Toto Macau belum ada putaran baru ({ttm_entry.get('based_on_latest')}).")

    # =========================================================================
    # 2. REKAP HARIAN 10 PASARAN: 1x per hari pada >= 23:30 WIB
    # =========================================================================
    cycle_date = get_daily_cycle_date(now_wib)
    last_daily_date = state.get("last_daily_date", "")

    should_send_daily = args.force_daily or (cycle_date is not None and cycle_date != last_daily_date)
    if should_send_daily:
        msg_daily = format_daily_message(pred_payload, prev_preds_map, data_markets, now_wib)
        ok_any = False
        for cid in chat_ids:
            if send_telegram_message(bot_token, cid, msg_daily):
                ok_any = True
                print(f"[TERKIRIM] Analisa Harian 10 Pasaran (siklus {cycle_date or 'manual'}) -> {cid}")
        if ok_any:
            if cycle_date is not None:
                state["last_daily_date"] = cycle_date
            state["last_daily_sent_wib"] = now_wib.strftime("%Y-%m-%d %H:%M:%S WIB")
            markets_dict = pred_payload.get("markets", {})
            for m_id, _, _ in DAILY_MARKET_ORDER:
                entry = markets_dict.get(m_id)
                if not entry:
                    continue
                old_snap = prev_preds_map.get(m_id)
                if (
                    old_snap is None
                    or int(entry.get("based_on_count", 0)) > int(old_snap.get("based_on_count", 0))
                    or str(entry.get("based_on_latest", "")) != str(old_snap.get("based_on_latest", ""))
                ):
                    prev_preds_map[m_id] = build_pred_snapshot(entry)
            state["last_sent_preds"] = prev_preds_map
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
