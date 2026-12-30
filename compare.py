"""팀과 단일 에이전트를 같은 입력으로 돌려 비교한다.

python compare.py run movie 1     입력 하나를 한 번 돌려 output/runs/movie-1.json 에 남긴다
python compare.py table           남은 기록을 모아 output/compare.json 과 표를 만든다
python compare.py proof game 1    남은 기록의 고쳐 쓴 글에 글 점검만 해 보고 output/proof/game-1.json 에 남긴다
"""
import json
import sys
import time
from pathlib import Path

from common import UNSURE, check_by_code

HERE = Path(__file__).parent
RUNS = HERE / "output" / "runs"
INPUTS = {d["id"]: d for d in json.loads((HERE / "data" / "inputs.json").read_text(encoding="utf-8"))}


def measure(result: dict, items: list) -> dict:
    """정답표와 맞춰 본다. 단정 = '원전에 있음'이나 '원전과 다름'이라고 한 판정."""
    got = {v["number"]: v for v in result["verdicts"]}
    right = wrong = sure = backed = 0
    for n, item in enumerate(items, 1):
        v = got.get(n)
        ok = bool(v) and v["verdict"] in item["answer"]
        right += ok
        if v and v["verdict"] != UNSURE:
            sure += 1
            backed += not check_by_code(v)
            wrong += not ok
    return {"문장 수": len(items), "정답과 같은 판정": right, "단정한 판정": sure, "원문에 있는 근거": backed, "틀린 단정": wrong,
            "검색 횟수": result["searches"], "토큰": result["tokens"], "걸린 시간(초)": result["seconds"]}


def run(input_id: str, turn: str) -> None:
    from baseline import run_single
    from graph import run_team
    data = INPUTS[input_id]
    text = " ".join(i["sentence"] for i in data["items"])
    team = run_team(text)
    single = run_single(text, budget=team["searches"])
    first = [v for w in team["works"] if w["round"] == 1 for v in w["items"]]
    team_m, single_m = measure(team, data["items"]), measure(single, data["items"])
    team_m["점검에서 걸린 것"] = len(team["problems"])
    team_m["점검 전 정답"] = measure({**team, "verdicts": first}, data["items"])["정답과 같은 판정"]
    keep = {k: team[k] for k in ("sentences", "skipped", "tasks", "works", "problems", "verdicts", "rewrite", "fixes", "times", "lead_tokens", "searches", "tokens", "seconds")}
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{input_id}-{turn}.json").write_text(json.dumps(
        {"input": input_id, "turn": turn, "team": keep, "single": single, "team_m": team_m, "single_m": single_m}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(input_id, turn, "팀", team_m, "\n        단일", single_m)


def proof(input_id: str, turn: str) -> None:
    """글 점검을 넣기 전의 기록에 그 단계만 해 본다. 원래 기록은 바꾸지 않는다."""
    from graph import proofread
    team, t0 = json.loads((RUNS / f"{input_id}-{turn}.json").read_text(encoding="utf-8"))["team"], time.time()
    got = proofread({**team, "started": t0})
    out = {"input": input_id, "turn": turn, "lines": len(team["rewrite"]), "fixes": got["fixes"], "tokens": got.get("lead_tokens", 0),
           "seconds": round(time.time() - t0, 1), "error": got["times"][0].get("error", "") if got.get("times") else ""}
    folder = HERE / "output" / "proof"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{input_id}-{turn}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def table() -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("[a-z]*.json"))]
    keys = ["정답과 같은 판정", "틀린 단정", "원문에 있는 근거", "단정한 판정", "검색 횟수", "토큰", "걸린 시간(초)"]
    out = []
    for input_id, data in INPUTS.items():
        for r in (r for r in rows if r["input"] == input_id):
            for who in ("team", "single"):
                m = r[who + "_m"]
                out.append({"입력": data["title"], "회": r["turn"], "누가": {"team": "팀", "single": "혼자"}[who], "문장 수": m["문장 수"], **{k: m[k] for k in keys}})
    (HERE / "output" / "compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    heads = list(out[0])
    print("| " + " | ".join(heads) + " |\n|" + "---|" * len(heads))
    for r in out:
        print("| " + " | ".join(f"{v:,}" if isinstance(v, (int, float)) else str(v) for v in r.values()) + " |")


if __name__ == "__main__":
    {"run": run, "proof": proof, "table": table}[sys.argv[1]](*sys.argv[2:4])
