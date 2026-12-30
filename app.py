"""데모 화면 서버. 실행: python app.py  →  http://127.0.0.1:8777

글을 받으면 대조관 팀을 뒤에서 돌리고, 화면이 진행 상태를 물어볼 때마다 지금까지의 결과를 돌려준다.
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from common import MAX_SENTENCES, split_sentences

HERE = Path(__file__).parent
RUNS = HERE / "output" / "runs"
INPUTS = json.loads((HERE / "data" / "inputs.json").read_text(encoding="utf-8"))
MAX_CHARS, MAX_JOBS = 1500, 2
KEEP = ("sentences", "skipped", "tasks", "works", "problems", "verdicts", "rewrite", "fixes", "times", "searches", "tokens", "seconds")

app = FastAPI()
jobs: dict[str, dict] = {}


class Ask(BaseModel):
    text: str


def work(job: dict, text: str) -> None:
    from graph import run_team   # 키가 없어도 저장된 예시는 볼 수 있게 여기서 불러온다

    def on_step(node: str, update: dict) -> None:
        for key in ("sentences", "tasks", "verdicts", "rewrite", "fixes"):
            if key in update:
                job[key] = update[key]
        for key in ("works", "times", "problems"):
            job[key] = job[key] + update.get(key, [])
        if node in ("plan", "review"):
            job["waiting"] = [{"idx": t["idx"], "title": t["title"], "begin": round(time.time() - job["started"], 1), "round": update.get("round", 1)}
                              for t in update.get("todo", [])]
        if node == "checker":
            done = update["works"][0]["idx"]
            job["waiting"] = [w for w in job["waiting"] if w["idx"] != done]

    try:
        final = run_team(text, on_step)
        job.update({k: final[k] for k in KEEP}, status="done", waiting=[])
    except Exception as e:
        job.update(status="error", error=f"{type(e).__name__}: {e}"[:300], waiting=[])


@app.post("/api/run")
def start(ask: Ask):
    text = ask.text.strip()
    if not text:
        raise HTTPException(400, "글을 먼저 넣어 주세요.")
    if len(text) > MAX_CHARS:
        raise HTTPException(400, f"글은 {MAX_CHARS:,}자까지 넣을 수 있어요. 지금은 {len(text):,}자예요.")
    count = len(split_sentences(text, limit=None))
    if not count:
        raise HTTPException(400, "대조할 문장을 찾지 못했어요. 문장 끝에 마침표를 찍어 주세요.")
    if count > MAX_SENTENCES:
        raise HTTPException(400, f"한 번에 {MAX_SENTENCES}문장까지 대조할 수 있어요. 지금은 {count}문장이에요.")
    if not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(400, "OPENAI_API_KEY 가 없어서 새로 대조할 수 없어요. README 의 실행 방법을 봐 주세요.")
    if sum(j["status"] == "running" for j in jobs.values()) >= MAX_JOBS:
        raise HTTPException(429, "지금 다른 글을 대조하고 있어요. 끝난 뒤에 다시 눌러 주세요.")
    key = uuid.uuid4().hex[:10]
    jobs[key] = {"status": "running", "text": text, "started": time.time(), "sentences": [], "tasks": [], "works": [], "times": [],
                 "problems": [], "verdicts": [], "rewrite": [], "waiting": []}
    threading.Thread(target=work, args=(jobs[key], text), daemon=True).start()
    return {"job": key}


@app.get("/api/job/{key}")
def job(key: str):
    if key not in jobs:
        raise HTTPException(404, "그 실행을 찾을 수 없어요.")
    return {**jobs[key], "now": round(time.time() - jobs[key]["started"], 1)}


@app.get("/api/inputs")
def inputs():
    return [{"id": d["id"], "title": d["title"], "text": " ".join(i["sentence"] for i in d["items"])} for d in INPUTS]


@app.get("/api/saved")
def saved():
    """비교 화면과 첫 화면 예시에 쓰는 저장된 실행 기록."""
    return [json.loads(p.read_text(encoding="utf-8")) for d in INPUTS for p in sorted(RUNS.glob(f"{d['id']}-*.json"))]


@app.get("/")
def home():
    return FileResponse(HERE / "web" / "index.html")


@app.get("/compare")
def compare():
    return FileResponse(HERE / "web" / "compare.html")


@app.get("/style.css")
def style():
    return FileResponse(HERE / "web" / "style.css")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8777)), log_level="warning")
