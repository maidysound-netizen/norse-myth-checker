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
    """비교 화면과 경주에 쓰는 저장된 실행 기록."""
    return [json.loads(p.read_text(encoding="utf-8")) for d in INPUTS for p in sorted(RUNS.glob(f"{d['id']}-*.json"))]


@app.get("/api/replay")
def replay():
    """첫 화면의 49초 재현과 예시 결과에 쓸 기록. 데모를 한 번 눌러 본 기록이다."""
    return json.loads((HERE / "output" / "demo-run.json").read_text(encoding="utf-8"))


@app.get("/api/race")
def race():
    """경주 화면에 쓸 기록. 글마다 두 번씩 돌린 팀과 혼자의 단계, 판정, 토큰, 시간을 모은다."""
    runs = []
    for r in (r for r in saved() if str(r["turn"]) in ("1", "2")):   # 세 번째부터는 경주에 쓰지 않는다
        data, team = next(d for d in INPUTS if d["id"] == r["input"]), r["team"]

        def side(result: dict) -> dict:
            got = {v["number"]: v["verdict"] for v in result["verdicts"]}
            verdicts = [got.get(n, "") for n in range(1, len(data["items"]) + 1)]
            return {"v": verdicts, "ok": [v in i["answer"] for v, i in zip(verdicts, data["items"])], "tok": result["tokens"],
                    "sec": result["seconds"], "n": result["searches"], "text": result["rewrite"]}

        def phase(name: str, label: str, turn: int | None = None) -> list:
            spans = [t for t in team["times"] if t["name"].startswith(name) and t.get("round") == turn]
            return [{"k": label, "a": min(t["begin"] for t in spans), "b": max(t["end"] for t in spans)}] if spans else []

        works = {(w["idx"] + 1, w["round"]): w for w in team["works"]}
        jobs = [(t, works[int(t["name"].split()[1]), t["round"]]) for t in team["times"] if t["name"].startswith("대조관")]
        runs.append({"id": f"{r['input']}-{r['turn']}", "title": data["title"].split(" (")[0], "turn": int(r["turn"]), "n": len(data["items"]),
                     "s": team["sentences"], "solo": side(r["single"]), "team": {
                         **side(team),
                         "phases": phase("기획", "기획") + phase("대조관", "대조", 1) + phase("점검", "점검", 1) + phase("대조관", "다시 대조", 2)
                                   + phase("점검", "다시 점검", 2) + phase("종합", "종합") + phase("글 점검", "글 점검"),
                         "jobs": [{"idx": w["idx"], "a": t["begin"], "b": t["end"], "n": len(w["queries"]), "err": bool(w["error"]),
                                   "v": {v["number"]: v["verdict"] for v in w["items"]}} for t, w in jobs]}})
    if [r["turn"] for r in runs] != [1, 2] * len(INPUTS):
        raise HTTPException(404, "글마다 1회와 2회 기록이 있어야 경주를 볼 수 있어요. python compare.py run movie 1 처럼 돌려 주세요.")

    def total(some: list) -> dict:
        out = {}
        for who in ("team", "solo"):
            each = {"tok": [r[who]["tok"] for r in some], "sec": [r[who]["sec"] for r in some], "ok": [sum(r[who]["ok"]) for r in some]}
            out[who] = {**{k: round(sum(v), 1) for k, v in each.items()}, **{k + "s": v for k, v in each.items()}}
        return out

    pairs = [runs[i:i + 2] for i in range(0, len(runs), 2)]
    return {"runs": runs, "byText": [{"title": p[0]["title"], "n": p[0]["n"], **total(p)} for p in pairs], "sum": total(runs)}


@app.get("/")
def home():
    return FileResponse(HERE / "web" / "index.html")


@app.get("/compare")
def compare():
    return FileResponse(HERE / "web" / "compare.html")


@app.get("/{name}")
def asset(name: str):
    if name not in ("style.css", "race.html", "replay.html", "cogiblin.png"):
        raise HTTPException(404, "그런 파일은 없어요.")
    return FileResponse(HERE / "web" / name)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8777)), log_level="warning")
