"""WanderAI FastAPI 後端入口。

啟動：uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import agents
import llm
import tools

app = FastAPI(title="WanderAI API", version="1.0.0")

origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"name": "WanderAI API", "docs": "/docs"}


@app.get("/api/health")
def health():
    return {"ok": True, "mode": llm.provider(), "model": llm.default_model(),
            "attractions": len(tools.ATTRACTIONS)}


@app.get("/api/attractions")
def attractions():
    return tools.ATTRACTIONS


def _final(events):
    result = None
    for e in events:
        if e["type"] == "result":
            result = e["itinerary"]
    return result


@app.post("/api/plan")
def plan(req: agents.TripRequest):
    try:
        return _final(agents.run_plan(req))
    except llm.LLMError as e:
        raise HTTPException(502, str(e))


@app.post("/api/plan/stream")
def plan_stream(req: agents.TripRequest):
    """以 Server-Sent Events 逐步回傳每個 Agent 的進度。"""

    def gen():
        try:
            for e in agents.run_plan(req):
                yield f"data: {json.dumps(e, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/modify")
def modify(body: agents.ModifyRequest):
    if not body.message.strip():
        raise HTTPException(400, "請輸入修改需求")
    try:
        return agents.run_modify(body)
    except llm.LLMError as e:
        raise HTTPException(502, str(e))
