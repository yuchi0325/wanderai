"""WanderAI 多階段 AI Agent 工作流程。

Planner → Researcher → Scheduler → Reviewer（必要時退回 Scheduler 修正一次）
另有 Modifier Agent 處理對話式修改。

每個 Agent 都有：
1. 專屬的 system prompt（角色、任務、輸出規則）
2. Pydantic 定義的輸出格式（Gemini 結構化 JSON）
3. 沒有 GEMINI_API_KEY 時的「示範模式」規則式實作，方便離線測試
"""
from __future__ import annotations

import re
import time
from typing import Iterator, Optional

from pydantic import BaseModel, Field

import llm
import tools

# ---------------------------------------------------------------- 資料格式


class TripRequest(BaseModel):
    destination: str = "京都"
    start_date: Optional[str] = None
    days: int = Field(3, ge=1, le=5)
    travelers: int = Field(2, ge=1, le=10)
    budget_twd: int = Field(12000, ge=1000, description="每人預算（新台幣，不含機票住宿）")
    preferences: list[str] = ["歷史文化", "美食"]
    pace: str = "適中"
    start_time: str = "09:00"
    notes: str = ""


class DayTheme(BaseModel):
    day: int
    theme: str
    areas: list[str]


class PlannerOut(BaseModel):
    analysis: str = Field(description="對使用者需求的分析，2-3 句")
    subtasks: list[str] = Field(description="拆解出的規劃子任務")
    daily_themes: list[DayTheme]
    constraints: list[str] = Field(description="排程時要遵守的限制")


class Pick(BaseModel):
    attraction_id: str
    reason: str = Field(description="推薦理由，需連結使用者偏好，30 字內")
    priority: int = Field(description="1=必去 2=推薦 3=備選")


class ResearcherOut(BaseModel):
    picks: list[Pick]
    notes: str


class StopPlan(BaseModel):
    attraction_id: str
    reason: str


class DayPlan(BaseModel):
    day: int
    theme: str
    start_time: str = Field(description="HH:MM")
    stops: list[StopPlan]


class SchedulerOut(BaseModel):
    days: list[DayPlan]
    summary: str = Field(description="整趟旅程的一段話摘要")


class ReviewerOut(BaseModel):
    score: int = Field(description="0-100 行程品質分數")
    verdict: str = Field(description="pass 或 revise")
    comment: str = Field(description="給使用者看的評語，2 句內")
    suggestions: list[str]
    revision_instructions: str = Field(description="若 verdict=revise，給 Scheduler 的具體修改指示")


class ModifierOut(BaseModel):
    intent: str = Field(description="使用者想做的修改，一句話")
    affected_days: list[int]
    days: list[DayPlan] = Field(description="只包含受影響日期的完整新排程")
    reply: str = Field(description="回覆使用者，說明改了什麼，2-3 句")


# ---------------------------------------------------------------- Prompts

PLANNER_SYS = """你是 WanderAI 的 Planner Agent（旅遊規劃總指揮）。
任務：分析使用者的旅遊需求，把「規劃整趟行程」拆解成子任務，並為每一天決定主題與區域。
規則：
- 同一天盡量集中在 1-2 個相鄰區域，減少交通時間。
- 京都可用區域：東山、祇園、河原町、伏見、嵐山、北山、左京、岡崎、二條、御所、京都車站、貴船、宇治。
- 依使用者偏好分配主題，偏好越重要出現越多天。
- 用繁體中文回答，只輸出 JSON。"""

RESEARCHER_SYS = """你是 WanderAI 的 Researcher Agent（景點研究員）。
任務：從「候選景點資料集」中挑出適合這趟旅程的景點與餐廳，並寫出推薦理由。
規則：
- 只能使用資料集裡的 id，絕對不可以自己編造景點或 id。
- 挑選數量約為「天數 × 每日建議景點數 + 3 個備選」，並包含每天的午餐、晚餐地點（標示「正餐」的項目）。
- 推薦理由必須連結到使用者的偏好或同行條件。
- 用繁體中文回答，只輸出 JSON。"""

SCHEDULER_SYS = """你是 WanderAI 的 Scheduler Agent（行程排程師）。
任務：依 Planner 的每日主題與 Researcher 的推薦，排出每天的景點「順序」。
規則：
- 只能使用提供的 attraction_id，每個景點整趟只能出現一次。
- 依地理位置排順序，相鄰區域放一起，避免來回折返。
- 中午 11:30-13:30 間安排一個正餐，傍晚 17:30-19:30 安排晚餐（若資料集有該區域的正餐）。
- 注意營業時間：早關門的寺院排前面，夜景、先斗町、祇園排傍晚。
- 每日景點數（不含正餐）不要超過步調上限。
- 時間與交通由系統工具計算，你只需決定 start_time 與順序。
- 用繁體中文回答，只輸出 JSON。"""

REVIEWER_SYS = """你是 WanderAI 的 Reviewer Agent（行程審查員）。
任務：根據系統規則檢查結果與完整行程，判斷行程是否合理：是否過於緊湊、預算是否合理、是否有時間衝突、是否符合使用者偏好。
規則：
- 有任何 level=error 的問題時，verdict 必須是 revise，並在 revision_instructions 寫出具體要刪除/替換/調整順序的景點 id。
- 只有 warning 或 info 時，可判斷為 pass，並在 suggestions 給使用者旅行小建議。
- 用繁體中文回答，只輸出 JSON。"""

MODIFIER_SYS = """你是 WanderAI 的行程調整 Agent。
任務：使用者會用自然語言要求修改既有行程。請保留原行程作為上下文，只修改受影響的日期，其他日期維持不變。
規則：
- 只能使用候選景點資料集裡的 id，不可編造；同一景點整趟只能出現一次（包含未修改的日期）。
- 「晚一點出門」→ 調整該日 start_time；「增加某類店」→ 在順路的位置插入該類景點；「減少交通」→ 集中區域或刪除最遠的點。
- 若使用者沒指定哪一天，選最適合的一天並在 reply 說明。
- days 只放受影響日期，且要列出該日「完整」的新景點順序。
- 用繁體中文回答，只輸出 JSON。"""


def _req_text(req: TripRequest) -> str:
    lim = tools.PACE_LIMITS.get(req.pace, tools.PACE_LIMITS["適中"])
    return (
        f"目的地：{req.destination}\n天數：{req.days} 天（出發日 {req.start_date or '未定'}）\n"
        f"人數：{req.travelers} 人\n每人預算：NT${req.budget_twd:,}（不含機票住宿，約 ¥{int(req.budget_twd / tools.JPY_TO_TWD):,}）\n"
        f"偏好：{'、'.join(req.preferences) or '無特別偏好'}\n步調：{req.pace}（每日景點上限 {lim['max_stops']}，建議 {lim['end']} 前結束）\n"
        f"每日預設出發時間：{req.start_time}\n其他需求：{req.notes or '無'}"
    )


def _compact_itinerary(it: dict) -> str:
    lines = []
    for d in it["days"]:
        lines.append(f"第{d['day']}天「{d['theme']}」出發 {d['start_time']}，結束 {d['end_time']}，交通 {d['travel_minutes']} 分")
        for s in d["stops"]:
            tr = f"（{s['transport']['mode']} {s['transport']['minutes']}分）" if s["transport"] else ""
            lines.append(f"  {s['start']}-{s['end']} {s['name']} id={s['attraction_id']} {tr}")
    b = it["budget"]
    lines.append(f"每人預估 NT${b['per_person_twd']:,} / 預算 NT${b['budget_twd_per_person']:,}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 驗證（防 AI 幻覺）


def sanitize_days(days: list[DayPlan], n_days: int, locked_ids: set[str] = frozenset()) -> tuple[list[DayPlan], list[str]]:
    """移除不存在或重複的 id、修正時間格式，回傳修正紀錄。"""
    fixes, seen = [], set(locked_ids)
    clean = []
    for d in days:
        if d.day < 1 or d.day > n_days:
            fixes.append(f"移除超出天數的第 {d.day} 天")
            continue
        if not re.fullmatch(r"\d{1,2}:\d{2}", d.start_time or ""):
            fixes.append(f"第 {d.day} 天時間格式錯誤「{d.start_time}」→ 改為 09:00")
            d.start_time = "09:00"
        stops = []
        for s in d.stops:
            if s.attraction_id not in tools.BY_ID:
                fixes.append(f"移除 AI 產生的不存在景點 id「{s.attraction_id}」")
            elif s.attraction_id in seen:
                fixes.append(f"移除重複景點「{tools.BY_ID[s.attraction_id]['name']}」")
            else:
                seen.add(s.attraction_id)
                stops.append(s)
        d.stops = stops
        clean.append(d)
    return clean, fixes


def fill_missing_days(days: list[DayPlan], n_days: int, fixes: list[str]) -> list[DayPlan]:
    have = {d.day for d in days}
    for n in range(1, n_days + 1):
        if n not in have:
            fixes.append(f"AI 漏排第 {n} 天，已補上空白日交由 Reviewer 退回修正")
            days.append(DayPlan(day=n, theme="待安排", start_time="09:00", stops=[]))
    return days


def assemble(req: TripRequest, plans: list[DayPlan], summary: str) -> dict:
    plans = sorted(plans, key=lambda d: d.day)
    days = [
        tools.build_day(p.day, req.start_date, p.theme, p.start_time, [s.model_dump() for s in p.stops])
        for p in plans
    ]
    it = {"trip": req.model_dump(), "summary": summary, "days": days}
    it["budget"] = tools.budget(days, req.travelers, req.budget_twd)
    return it


def _plans_from_itinerary(it: dict) -> list[DayPlan]:
    return [
        DayPlan(day=d["day"], theme=d["theme"], start_time=d["start_time"],
                stops=[StopPlan(attraction_id=s["attraction_id"], reason=s["reason"]) for s in d["stops"]])
        for d in it["days"]
    ]


# ---------------------------------------------------------------- 示範模式（無 API Key）

AREA_GROUPS = {
    "東山祇園": ["東山", "祇園"],
    "嵐山": ["嵐山"],
    "金閣寺與北山": ["北山", "二條", "御所"],
    "伏見稻荷與東山南側": ["伏見", "東山"],
    "哲學之道與岡崎": ["左京", "岡崎"],
    "河原町美食購物": ["河原町", "京都車站"],
    "親子梅小路": ["京都車站"],
}


def _score(a: dict, prefs: list[str]) -> int:
    return sum(2 for c in a["category"] if c in prefs) + (1 if "拍照" in a["category"] else 0)


def mock_planner(req: TripRequest) -> PlannerOut:
    order = ["東山祇園", "嵐山", "伏見稻荷與東山南側", "金閣寺與北山", "哲學之道與岡崎", "河原町美食購物"]
    if "親子" in req.preferences:
        order.insert(1, "親子梅小路")
    if "購物" in req.preferences:
        order.remove("河原町美食購物")
        order.insert(2, "河原町美食購物")
    themes = [DayTheme(day=i + 1, theme=order[i], areas=AREA_GROUPS[order[i]]) for i in range(req.days)]
    return PlannerOut(
        analysis=f"{req.travelers} 人 {req.days} 天京都行，偏好{'、'.join(req.preferences)}，步調{req.pace}。（示範模式：規則式規劃）",
        subtasks=["分析需求與偏好", "依區域分配每日主題", "挑選景點與餐廳", "排定順序與時間", "檢查預算與合理性"],
        daily_themes=themes,
        constraints=[f"每日景點上限 {tools.PACE_LIMITS[req.pace]['max_stops']}", "每天安排午餐與晚餐"],
    )


def mock_researcher(req: TripRequest, plan: PlannerOut) -> ResearcherOut:
    areas = {a for t in plan.daily_themes for a in t.areas}
    picks = []
    for a in sorted(tools.ATTRACTIONS, key=lambda x: -_score(x, req.preferences)):
        if a["area"] in areas:
            hit = [c for c in a["category"] if c in req.preferences]
            picks.append(Pick(attraction_id=a["id"], reason=f"符合你的{'、'.join(hit)}偏好" if hit else "順路的經典景點",
                              priority=1 if hit else 2))
    return ResearcherOut(picks=picks, notes="示範模式：依偏好類別計分挑選")


def mock_scheduler(req: TripRequest, plan: PlannerOut, research: ResearcherOut, feedback: str = "") -> SchedulerOut:
    lim = tools.PACE_LIMITS.get(req.pace, tools.PACE_LIMITS["適中"])["max_stops"] - 1
    banned = {a["id"] for a in tools.ATTRACTIONS if a["name"] in feedback}  # Reviewer 點名有問題的景點
    used: set[str] = set()
    reason = {p.attraction_id: p.reason for p in research.picks}
    days = []
    for t in plan.daily_themes:
        pool = [tools.BY_ID[p.attraction_id] for p in research.picks
                if tools.BY_ID[p.attraction_id]["area"] in t.areas
                and p.attraction_id not in used and p.attraction_id not in banned]
        sights = [a for a in pool if not a.get("meal")][:lim]
        meals = [a for a in pool if a.get("meal")]
        lunch = next((m for m in meals if tools.to_min(m["open"]) <= tools.to_min("11:30")), None)
        dinner = next((m for m in meals if m is not lunch and tools.close_min(m) >= tools.to_min("20:00")), None)
        sights.sort(key=lambda a: (tools.close_min(a), a["lng"]))  # 早關門的先去
        seq = sights[:]
        if lunch:  # 插在預計 11:30 之後的第一個位置
            idx = len(seq)
            for i in range(len(seq) + 1):
                trial = tools.build_day(1, None, "", req.start_time, [{"attraction_id": a["id"]} for a in seq[:i]])
                if tools.to_min(trial["end_time"]) >= tools.to_min("11:30"):
                    idx = i
                    break
            seq.insert(idx, lunch)
        if dinner:
            seq.append(dinner)
        for a in seq:
            used.add(a["id"])
        days.append(DayPlan(day=t.day, theme=t.theme, start_time=req.start_time,
                            stops=[StopPlan(attraction_id=a["id"], reason=reason.get(a["id"], "")) for a in seq]))
    return SchedulerOut(days=days, summary=f"以區域分組的 {req.days} 天京都{('、'.join(req.preferences))}之旅（示範模式）。")


def mock_reviewer(issues: list[dict]) -> ReviewerOut:
    errs = [i for i in issues if i["level"] == "error"]
    return ReviewerOut(
        score=max(40, 95 - 15 * len(errs) - 4 * sum(i["level"] == "warning" for i in issues)),
        verdict="revise" if errs else "pass",
        comment="行程大致順暢。" if not errs else "有需要修正的時間或預算問題。",
        suggestions=["熱門寺院建議早上前往避開人潮", "購買巴士一日券可節省交通費"],
        revision_instructions="；".join(i["message"] for i in errs),
    )


DAY_WORDS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


def mock_modifier(it: dict, message: str) -> ModifierOut:
    plans = _plans_from_itinerary(it)
    m = re.search(r"第\s*([一二三四五1-5])\s*天", message)
    day = DAY_WORDS[m.group(1)] if m else 1
    day = min(day, len(plans))
    p = plans[day - 1]
    used = {s.attraction_id for d in plans for s in d.stops}
    intent, reply = "調整行程", ""
    if re.search(r"晚一?點|睡晚|晚點出門", message):
        p.start_time = tools.to_hhmm(tools.to_min(p.start_time) + 90)
        intent, reply = "延後出門時間", f"已把第 {day} 天出發時間延後到 {p.start_time}。"
    elif re.search(r"甜點|咖啡|下午茶", message):
        areas = {tools.BY_ID[s.attraction_id]["area"] for s in p.stops}
        cands = [a for a in tools.ATTRACTIONS if "甜點" in a["category"] and a["id"] not in used]
        cands.sort(key=lambda a: (a["area"] not in areas))
        if cands:
            p.stops.insert(max(1, len(p.stops) - 1), StopPlan(attraction_id=cands[0]["id"], reason="依你的要求加入甜點店"))
            intent, reply = "增加甜點店", f"已在第 {day} 天加入「{cands[0]['name']}」。"
    elif re.search(r"交通|太遠|少走|輕鬆|太累|少一點", message):
        far = max((s for s in p.stops if not tools.BY_ID[s.attraction_id].get("meal")),
                  key=lambda s: tools.haversine_km(tools.BY_ID[s.attraction_id], tools.BY_ID[p.stops[0].attraction_id]),
                  default=None)
        if far and len(p.stops) > 2:
            p.stops.remove(far)
            intent, reply = "減少交通／放慢步調", f"已移除第 {day} 天距離最遠的「{tools.BY_ID[far.attraction_id]['name']}」。"
    if not reply:
        reply = "示範模式只支援：晚一點出門、增加甜點／咖啡、減少交通。設定 Gemini API Key 後可理解任意需求。"
    return ModifierOut(intent=intent, affected_days=[day], days=[p], reply=reply)


# ---------------------------------------------------------------- 工作流程


def _call(name: str, system: str, prompt: str, schema, mock_fn):
    if llm.is_enabled():
        out, info = llm.generate_json(system, prompt, schema)
        return out, info
    t0 = time.time()
    out = mock_fn()
    return out, {"model": "demo-rule-based", "ms": int((time.time() - t0) * 1000), "tokens": None}


def run_plan(req: TripRequest) -> Iterator[dict]:
    """依序執行 Agent，每一步 yield 一個事件給前端顯示進度，最後 yield 結果。"""
    log = []

    def ev(agent, status, title, detail=None, info=None):
        e = {"type": "agent", "agent": agent, "status": status, "title": title, "detail": detail, "info": info}
        if status == "done":
            log.append(e)
        return e

    yield {"type": "mode", "mode": llm.provider()}

    # 1. Planner
    yield ev("Planner", "running", "分析需求、拆解任務")
    plan, info = _call("Planner", PLANNER_SYS, _req_text(req) + "\n\n請拆解任務並決定每日主題。",
                       PlannerOut, lambda: mock_planner(req))
    plan.daily_themes = plan.daily_themes[: req.days]
    yield ev("Planner", "done", "完成任務拆解", plan.model_dump(), info)

    # 2. Researcher
    yield ev("Researcher", "running", "從資料集挑選景點")
    prompt = (f"{_req_text(req)}\n\nPlanner 每日主題：\n"
              + "\n".join(f"第{t.day}天 {t.theme}（{'、'.join(t.areas)}）" for t in plan.daily_themes)
              + f"\n\n候選景點資料集：\n{tools.candidates_text()}")
    research, info = _call("Researcher", RESEARCHER_SYS, prompt, ResearcherOut, lambda: mock_researcher(req, plan))
    bad = [p.attraction_id for p in research.picks if p.attraction_id not in tools.BY_ID]
    research.picks = [p for p in research.picks if p.attraction_id in tools.BY_ID]
    detail = research.model_dump()
    detail["removed_invalid_ids"] = bad
    yield ev("Researcher", "done", f"挑選 {len(research.picks)} 個景點", detail, info)

    # 3 & 4. Scheduler ⇄ Reviewer（最多修正一次）
    feedback = ""
    itinerary, review, issues = None, None, []
    for round_no in (1, 2):
        label = "排定每日路線" if round_no == 1 else "依審查意見修正行程"
        yield ev("Scheduler", "running", label)
        ids = [p.attraction_id for p in research.picks]
        prompt = (f"{_req_text(req)}\n\n每日主題：\n"
                  + "\n".join(f"第{t.day}天 {t.theme}（{'、'.join(t.areas)}）" for t in plan.daily_themes)
                  + "\n\nResearcher 推薦（priority 1=必去）：\n"
                  + "\n".join(f"- {p.attraction_id}（P{p.priority}）{p.reason}" for p in research.picks)
                  + f"\n\n景點詳細資料：\n{tools.candidates_text(ids)}")
        if feedback:
            prompt += f"\n\n上一版行程：\n{_compact_itinerary(itinerary)}\n\nReviewer 要求修改：{feedback}"
        sched, info = _call("Scheduler", SCHEDULER_SYS, prompt, SchedulerOut,
                            lambda: mock_scheduler(req, plan, research, feedback))
        days, fixes = sanitize_days(sched.days, req.days)
        days = fill_missing_days(days, req.days, fixes)
        itinerary = assemble(req, days, sched.summary)
        yield ev("Scheduler", "done", f"第 {round_no} 版行程完成",
                 {"days": [{"day": d["day"], "stops": [s["name"] for s in d["stops"]]} for d in itinerary["days"]],
                  "fixes": fixes}, info)

        yield ev("Reviewer", "running", "檢查時間、預算與緊湊度")
        issues = tools.rule_check(itinerary, req.pace)
        prompt = (f"{_req_text(req)}\n\n行程：\n{_compact_itinerary(itinerary)}\n\n系統規則檢查結果：\n"
                  + ("\n".join(f"- [{i['level']}] {i['message']}" for i in issues) or "- 無問題"))
        review, info = _call("Reviewer", REVIEWER_SYS, prompt, ReviewerOut, lambda: mock_reviewer(issues))
        if any(i["level"] == "error" for i in issues):
            review.verdict = "revise"  # 規則檢查有 error 時強制修正，不完全相信 LLM 判斷
        yield ev("Reviewer", "done", f"評分 {review.score}，{'通過' if review.verdict == 'pass' else '需要修正'}",
                 {**review.model_dump(), "issues": issues}, info)
        if review.verdict == "pass" or round_no == 2:
            break
        feedback = review.revision_instructions or "；".join(i["message"] for i in issues if i["level"] == "error")

    itinerary["review"] = {"score": review.score, "verdict": review.verdict, "comment": review.comment,
                           "suggestions": review.suggestions, "issues": issues}
    itinerary["plan"] = plan.model_dump()
    itinerary["agent_log"] = log
    itinerary["mode"] = llm.provider()
    yield {"type": "result", "itinerary": itinerary}


class ModifyRequest(BaseModel):
    itinerary: dict
    message: str
    history: list[dict] = []


def run_modify(body: ModifyRequest) -> dict:
    it = body.itinerary
    req = TripRequest(**it["trip"])
    hist = "\n".join(f"{h.get('role')}: {h.get('content')}" for h in body.history[-6:])
    prompt = (f"{_req_text(req)}\n\n目前行程：\n{_compact_itinerary(it)}\n\n最近對話：\n{hist or '無'}"
              f"\n\n使用者的修改需求：「{body.message}」\n\n候選景點資料集：\n{tools.candidates_text()}")
    out, info = _call("Modifier", MODIFIER_SYS, prompt, ModifierOut, lambda: mock_modifier(it, body.message))

    affected = {d.day for d in out.days}
    keep = [p for p in _plans_from_itinerary(it) if p.day not in affected]
    locked = {s.attraction_id for p in keep for s in p.stops}
    new_days, fixes = sanitize_days(out.days, req.days, locked)
    old_by_day = {d["day"]: d for d in it["days"]}
    new_it = assemble(req, keep + new_days, it.get("summary", ""))
    issues = tools.rule_check(new_it, req.pace)
    changes = []
    for d in new_it["days"]:
        if d["day"] in affected:
            before = [s["name"] for s in old_by_day[d["day"]]["stops"]]
            after = [s["name"] for s in d["stops"]]
            changes.append({
                "day": d["day"],
                "added": [n for n in after if n not in before],
                "removed": [n for n in before if n not in after],
                "start_time": [old_by_day[d["day"]]["start_time"], d["start_time"]],
            })
    old_review = it.get("review", {})
    new_it["review"] = {**old_review, "issues": issues}
    new_it["plan"] = it.get("plan")
    new_it["mode"] = it.get("mode")
    new_it["agent_log"] = it.get("agent_log", []) + [{
        "type": "agent", "agent": "Modifier", "status": "done", "title": out.intent,
        "detail": {"request": body.message, **out.model_dump(), "fixes": fixes}, "info": info}]
    return {"itinerary": new_it, "reply": out.reply, "intent": out.intent, "changes": changes, "fixes": fixes}
