"""確定性的工具函式：距離、交通時間、排時間、預算與規則檢查。

設計原則：LLM 負責「選什麼、怎麼排、為什麼」，
需要精確計算的部分（時間、距離、金額、營業時間）一律交給 Python，
避免 LLM 算錯數字或產生不存在的時間。
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "kyoto_attractions.json"
ATTRACTIONS: list[dict] = json.loads(DATA_PATH.read_text(encoding="utf-8"))
BY_ID: dict[str, dict] = {a["id"]: a for a in ATTRACTIONS}

JPY_TO_TWD = 0.21  # 約略匯率，僅供預算估算
PACE_LIMITS = {  # 每日最多景點數、建議結束時間
    "輕鬆": {"max_stops": 4, "end": "19:30"},
    "適中": {"max_stops": 6, "end": "21:00"},
    "緊湊": {"max_stops": 8, "end": "22:00"},
}
MEAL_FALLBACK_JPY = 1500  # 行程中沒排到午/晚餐時，每餐每人預估費用


def to_min(t: str) -> int:
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def to_hhmm(m: int) -> str:
    m = max(0, m)
    return f"{m // 60:02d}:{m % 60:02d}"


def close_min(a: dict) -> int:
    """關門時間（分鐘）；若關門早於開門，代表營業到隔天凌晨。"""
    c, o = to_min(a["close"]), to_min(a["open"])
    return c + 24 * 60 if c <= o else c


def haversine_km(a: dict, b: dict) -> float:
    r = 6371
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dp = p2 - p1
    dl = math.radians(b["lng"] - a["lng"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def travel(a: dict, b: dict) -> dict:
    """估算兩點間交通方式、時間與每人車資。"""
    d = haversine_km(a, b) * 1.3  # 乘上繞路係數
    if d <= 1.3:
        return {"mode": "步行", "minutes": max(3, round(d / 4.5 * 60)), "cost_jpy": 0, "km": round(d, 1)}
    if d <= 7:
        return {"mode": "公車/地鐵", "minutes": round(10 + d / 18 * 60), "cost_jpy": 230, "km": round(d, 1)}
    return {"mode": "電車", "minutes": round(12 + d / 35 * 60), "cost_jpy": 300 + int(d * 15), "km": round(d, 1)}


def candidates_text(ids: list[str] | None = None) -> str:
    """把景點資料整理成給 LLM 讀的精簡清單。"""
    rows = []
    for a in ATTRACTIONS:
        if ids and a["id"] not in ids:
            continue
        rows.append(
            f'- id={a["id"]} | {a["name"]} | 區域:{a["area"]} | 類型:{"/".join(a["category"])}'
            f' | 停留{a["duration_min"]}分 | 門票/花費¥{a["price_jpy"]} | {a["open"]}-{a["close"]}'
            f' | 適合:{a["best_time"]}{" | 正餐" if a.get("meal") else ""}'
        )
    return "\n".join(rows)


def build_day(day_num: int, start_date: str | None, theme: str, start_time: str, stops: list[dict]) -> dict:
    """依照景點順序計算每站時間、交通與費用（Scheduler 的計算工具）。"""
    cur = to_min(start_time)
    out, prev = [], None
    travel_total, transport_cost = 0, 0
    for s in stops:
        a = BY_ID[s["attraction_id"]]
        tr = travel(prev, a) if prev else None
        if tr:
            cur += tr["minutes"]
            travel_total += tr["minutes"]
            transport_cost += tr["cost_jpy"]
        wait = max(0, to_min(a["open"]) - cur)
        cur += wait
        start = cur
        dur = int(s.get("duration_min") or a["duration_min"])
        cur += dur
        out.append({
            "attraction_id": a["id"],
            "name": a["name"],
            "name_ja": a["name_ja"],
            "area": a["area"],
            "category": a["category"],
            "is_meal": bool(a.get("meal")),
            "lat": a["lat"],
            "lng": a["lng"],
            "start": to_hhmm(start),
            "end": to_hhmm(cur),
            "duration_min": dur,
            "wait_min": wait,
            "open": a["open"],
            "close": a["close"],
            "price_jpy": a["price_jpy"],
            "transport": tr,
            "reason": s.get("reason") or "",
            "description": a["description"],
            "tip": a["tip"],
        })
        prev = a
    d = None
    if start_date:
        try:
            d = (date.fromisoformat(start_date) + timedelta(days=day_num - 1)).isoformat()
        except ValueError:
            d = None
    return {
        "day": day_num,
        "date": d,
        "theme": theme,
        "start_time": start_time,
        "end_time": out[-1]["end"] if out else start_time,
        "travel_minutes": travel_total,
        "transport_jpy": transport_cost,
        "stops": out,
    }


def budget(days: list[dict], travelers: int, budget_twd_per_person: int) -> dict:
    attractions = food = transport = extra_meals = 0
    for d in days:
        transport += d["transport_jpy"]
        meals = 0
        for s in d["stops"]:
            if s["is_meal"] or "甜點" in s["category"] or s["attraction_id"] == "nishiki":
                food += s["price_jpy"]
                meals += 1 if s["is_meal"] else 0
            else:
                attractions += s["price_jpy"]
        extra_meals += max(0, 2 - meals) * MEAL_FALLBACK_JPY  # 沒排到的午/晚餐
    food += extra_meals
    per_person = attractions + food + transport
    per_person_twd = round(per_person * JPY_TO_TWD)
    return {
        "per_person_jpy": per_person,
        "per_person_twd": per_person_twd,
        "group_twd": per_person_twd * travelers,
        "attractions_jpy": attractions,
        "food_jpy": food,
        "transport_jpy": transport,
        "budget_twd_per_person": budget_twd_per_person,
        "within_budget": per_person_twd <= budget_twd_per_person,
        "jpy_to_twd": JPY_TO_TWD,
        "note": "不含機票與住宿；未排入的午晚餐以每餐 ¥1,500 估算",
    }


def rule_check(itinerary: dict, pace: str) -> list[dict]:
    """Reviewer 的規則檢查：營業時間、過度緊湊、交通過長、預算、重複景點。"""
    issues = []
    lim = PACE_LIMITS.get(pace, PACE_LIMITS["適中"])
    seen: dict[str, int] = {}
    for d in itinerary["days"]:
        n = d["day"]
        if not d["stops"]:
            issues.append({"day": n, "level": "error", "message": f"第 {n} 天沒有安排任何景點"})
            continue
        for s in d["stops"]:
            if s["attraction_id"] in seen:
                issues.append({"day": n, "level": "error", "message": f"「{s['name']}」與第 {seen[s['attraction_id']]} 天重複"})
            seen[s["attraction_id"]] = n
            if to_min(s["end"]) > close_min(s) and s["close"] != "23:59":
                issues.append({"day": n, "level": "error", "message": f"「{s['name']}」{s['close']} 關門，但預計 {s['end']} 才離開"})
            if s["wait_min"] >= 60:
                issues.append({"day": n, "level": "warning", "message": f"「{s['name']}」前有 {s['wait_min']} 分鐘空檔（等開門），可再安排景點或自由活動"})
            elif s["wait_min"] >= 30:
                issues.append({"day": n, "level": "info", "message": f"「{s['name']}」前有 {s['wait_min']} 分鐘自由時間"})
            if s["transport"] and s["transport"]["minutes"] >= 50:
                issues.append({"day": n, "level": "warning", "message": f"前往「{s['name']}」交通約 {s['transport']['minutes']} 分鐘"})
        sight = [s for s in d["stops"] if not s["is_meal"]]
        if len(sight) > lim["max_stops"]:
            issues.append({"day": n, "level": "warning", "message": f"第 {n} 天安排 {len(sight)} 個景點，對「{pace}」步調來說太多"})
        if to_min(d["end_time"]) > to_min(lim["end"]):
            issues.append({"day": n, "level": "warning", "message": f"第 {n} 天 {d['end_time']} 才結束，晚於建議的 {lim['end']}"})
        if d["travel_minutes"] > 150:
            issues.append({"day": n, "level": "warning", "message": f"第 {n} 天交通合計 {d['travel_minutes']} 分鐘，偏長"})
        if not any(s["is_meal"] for s in d["stops"]):
            issues.append({"day": n, "level": "info", "message": f"第 {n} 天沒有安排正餐地點"})
    b = itinerary["budget"]
    if not b["within_budget"]:
        issues.append({"day": None, "level": "error", "message": f"每人預估 NT${b['per_person_twd']:,}，超出預算 NT${b['budget_twd_per_person']:,}"})
    return issues
