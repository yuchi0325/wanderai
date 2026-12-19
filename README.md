# WanderAI — AI 互動式旅遊規劃平台

輸入目的地、天數、預算、人數與偏好，由 **Groq 或 Gemini 驅動的 4 個 AI Agent**（Planner → Researcher → Scheduler → Reviewer）協作產生京都行程，前端以**每日時間軸、景點卡片、地圖**呈現，並可用**自然語言對話修改**行程、儲存與匯出旅遊手冊 PDF。

```
wanderai/
├── backend/                 # Python + FastAPI + Groq / Gemini API
│   ├── main.py              # API 入口（/api/plan/stream、/api/modify …）
│   ├── agents.py            # 4 個 Agent + 修改 Agent 的 Prompt、輸出格式、工作流程
│   ├── llm.py               # Groq / Gemini 結構化 JSON 呼叫、模型備援、錯誤處理
│   ├── tools.py             # 距離/交通/時間/預算計算與規則檢查（不交給 LLM 算）
│   ├── data/kyoto_attractions.json   # 43 筆京都景點與餐廳資料集
│   └── requirements.txt
├── frontend/                # Next.js + Tailwind CSS + Leaflet 地圖
│   ├── app/page.tsx         # 主畫面：表單 → Agent 進度 → 行程結果
│   ├── components/          # TripForm、AgentProgress、DayTimeline、TripMap、ChatPanel、Booklet
│   └── lib/                 # API 呼叫、型別、UI 設定
└── render.yaml              # Render 後端部署設定
```

## 1. 準備 API 金鑰（Groq 或 Gemini 擇一）

- **Groq**（推薦，速度快）：https://console.groq.com/keys →「Create API Key」，金鑰以 `gsk_` 開頭。
- **Gemini**：https://aistudio.google.com/apikey →「Create API key」，金鑰以 `AIza` 開頭。

在 `backend` 資料夾新增一個檔名為 `.env` 的檔案（可複製 `.env.example` 再改名），內容寫：
```
GROQ_API_KEY=你的金鑰
```
後端啟動時會自動讀取。`.env` 已被 `.gitignore` 排除，**不會上傳到 GitHub；也不要把金鑰貼在程式碼、聊天或截圖裡。**

> 沒設定金鑰時，後端會自動進入「示範模式」（規則式邏輯），網站仍可操作，畫面左上角顯示 🟡。設定成功會顯示 🟢 Groq 或 🟢 Gemini。

## 2. 本機執行（Windows，用 `py` 指令）

可直接在 VS Code 打開 `wanderai` 資料夾，用 `` Ctrl+` `` 開終端機。

```
# 終端機 1：後端
cd backend
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
打開 http://localhost:8000/api/health，看到 `"mode":"groq"` 就成功了（`"demo"` 代表沒讀到金鑰）。

```
# 終端機 2（按終端機右上角＋新增）：前端
cd frontend
npm install
npm run dev
```
打開 http://localhost:3000。

Mac 把 `py` 改成 `python3`、`.venv\Scripts\activate` 改成 `source .venv/bin/activate`。

前端預設連 `http://localhost:8000`；要改後端網址，在 `frontend/.env.local` 設定 `NEXT_PUBLIC_API_URL`。
可選環境變數：`GROQ_MODEL`（預設 `openai/gpt-oss-120b`，不可用時自動改試 `llama-3.3-70b-versatile` 等）、`GEMINI_MODEL`、`ALLOWED_ORIGINS`。

## 3. 部署（產生給老師的公開連結）

### 3-1 上傳到 GitHub
在 GitHub 建立新 repository（Public），把整個 `wanderai` 資料夾推上去：
```bash
cd wanderai
git init && git add . && git commit -m "WanderAI"
git branch -M main
git remote add origin https://github.com/你的帳號/wanderai.git
git push -u origin main
```

### 3-2 後端 → Render（免費）
1. 到 https://render.com 用 GitHub 登入 →「New」→「Blueprint」→ 選這個 repo（會讀取 `render.yaml`）。
   也可手動選「Web Service」：Root Directory 填 `backend`，Build `pip install -r requirements.txt`，Start `uvicorn main:app --host 0.0.0.0 --port $PORT`。
2. 在 Environment 加入 `GROQ_API_KEY`（或 `GEMINI_API_KEY`）。
3. 部署完成後得到網址，例如 `https://wanderai-api.onrender.com`，打開 `/api/health` 應看到 `"mode":"groq"`。

> Render 免費方案閒置 15 分鐘會休眠，第一次開啟約需 30–60 秒喚醒。**錄 Demo 或給老師看之前，先打開一次 `/api/health`。**

### 3-3 前端 → Vercel（免費）
1. 到 https://vercel.com 用 GitHub 登入 →「Add New Project」→ 選這個 repo。
2. **Root Directory 選 `frontend`**。
3. Environment Variables 加 `NEXT_PUBLIC_API_URL` = 上一步 Render 網址（結尾不要加 `/`）。
4. Deploy，得到 `https://wanderai-xxx.vercel.app` → 這就是簡報要附的「實作結果連結」。
5. 用無痕視窗打開確認可以正常規劃（確認權限是公開的）。

## 4. 系統設計重點

| 設計 | 做法 | 原因 |
|---|---|---|
| 多 Agent 分工 | Planner/Researcher/Scheduler/Reviewer 各有 system prompt 與 Pydantic 輸出格式 | 單一 prompt 一次產生整份行程容易遺漏、難除錯 |
| 結構化 JSON | Groq `json_schema`（不支援時退回 JSON mode）或 Gemini `response_schema` 指定格式，再用 Pydantic 驗證 | 前端可直接渲染時間軸、卡片、地圖 |
| LLM 決策 + Python 計算 | LLM 只決定「去哪、順序、理由」，時間/距離/金額由 `tools.py` 計算 | LLM 會算錯時間、編造營業時間 |
| 防幻覺 | 景點只能從資料集 id 選擇；不存在的 id、重複景點、錯誤時間格式會被自動移除並顯示在 Agent 紀錄 | 避免出現不存在或錯誤的景點 |
| Reviewer 退回機制 | 規則檢查（營業時間、過度緊湊、預算、交通）有 error 時，強制退回 Scheduler 修正一次 | 不完全相信 LLM 自評 |
| 對話修改 | Modifier Agent 讀取現有行程與最近對話，只回傳受影響日期，其餘日期鎖定不變 | 避免改一件事就整份行程重排 |
| 串流進度 | `/api/plan/stream` 以 SSE 逐步回傳每個 Agent 結果 | 使用者看得到 AI 正在做什麼，等待不焦慮 |

## 5. 目前限制
- 只支援京都、1–5 天；景點資料為手動整理的 43 筆，營業時間/票價可能變動。
- 交通時間以直線距離 × 繞路係數估算，非即時路線；匯率為固定值。
- 儲存功能使用瀏覽器 localStorage，換裝置不會同步。
