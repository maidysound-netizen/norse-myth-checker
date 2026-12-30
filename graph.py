"""대조관 팀: 기획(코디네이터) → 대조관 여러 명(동시) → 점검(코드 + 코디네이터) → 종합(코디네이터) → 글 점검(코디네이터)"""
import operator
import sys
import time
from typing import Annotated, Callable, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

import edda
from common import (DIFFERENT, FOUND, LEAD_MODEL, MAX_RETRY, MAX_TASKS, RULES, SEARCH_BUDGET, UNSURE, WORKER_MODEL,
                    Verdict, chat, check_by_code, search_edda, searches_of, split_sentences, tokens_of)


class TeamState(TypedDict):
    text: str
    sentences: list                              # 입력 글의 문장. 번호는 1부터
    skipped: list                                # 신화 내용이 아니라서 판정하지 않는 문장 번호
    tasks: list                                  # 코디네이터가 나눈 과제 [{title, brief, numbers}]
    todo: list                                   # 이번 바퀴에 띄울 과제
    round: int
    works: Annotated[list, operator.add]         # 대조관 결과. 다시 맡긴 결과도 덮어쓰지 않고 이어 붙인다
    problems: Annotated[list, operator.add]      # 점검에서 걸린 것 [{round, number, by, why}]
    verdicts: list                               # 점검을 통과한 최종 판정
    rewrite: list                                # 원전에 맞게 고쳐 쓴 글 [{text, numbers}]
    fixes: list                                  # 글 점검에서 바로잡은 줄 [{line, before, after, why}]
    lead_tokens: Annotated[int, operator.add]
    started: float
    times: Annotated[list, operator.add]         # 노드마다 시작과 끝 시각(초)


class WorkerState(TypedDict):
    """대조관 한 명이 읽는 것. 전체 글과 다른 대조관의 결과는 보지 못한다."""
    task: dict
    claims: list          # [{number, text}]
    others: list          # 다른 대조관이 맡은 과제 제목
    feedback: list        # 다시 맡길 때만: 점검에서 걸린 이유
    round: int
    started: float


class Task(BaseModel):
    title: str = Field(description="과제 제목. 인물이나 이야기 이름. 예: 로키의 가족")
    brief: str = Field(description="대조관에게 주는 지시. 에다에서 무엇을 찾아 무엇과 맞춰 볼지. 찾을 때 쓸 영어 이름을 넣는다")
    numbers: list[int] = Field(description="맡길 문장 번호")


class Plan(BaseModel):
    tasks: list[Task]
    skipped: list[int] = Field(description="신화 내용을 말하지 않아 판정할 수 없는 문장 번호 (감상, 인사 등)")


class Weak(BaseModel):
    number: int
    why: str = Field(description="대목이 판정을 뒷받침하지 못하는 이유. 무엇을 다시 찾아야 하는지까지 한 문장으로")


class Review(BaseModel):
    weak: list[Weak] = Field(description="대목을 읽어도 판정을 뒷받침하지 못하는 것만. 없으면 빈 목록")


class Line(BaseModel):
    text: str = Field(description="고쳐 쓴 문장 하나. 문장 번호는 글에 쓰지 않는다")
    numbers: list[int] = Field(description="근거가 된 판정의 문장 번호")


class Rewrite(BaseModel):
    lines: list[Line]


class Fix(BaseModel):
    line: int = Field(description="뜻이 달라진 줄의 번호")
    why: str = Field(description="근거와 무엇이 다른지 쉬운 한국어 한 문장으로")
    text: str = Field(description="그 줄만 바로잡은 문장 하나. 쉬운 해요체. 줄 번호는 쓰지 않는다")


class Proof(BaseModel):
    wrong: list[Fix] = Field(description="근거와 뜻이 달라진 줄만. 없으면 빈 목록")


PLAN_PROMPT = f"""너는 북유럽신화 대조팀의 코디네이터다. 번호가 붙은 문장들을 읽고, 원전 에다와 맞춰 볼 과제로 나눈다.
- 같은 대목을 찾아보면 함께 풀리는 문장끼리 묶는다. 기준은 인물이나 이야기다.
- 과제는 1~{MAX_TASKS}개. 문장이 서너 개뿐이거나 한 이야기면 1개로 충분하다. 억지로 나누지 않는다.
- 문장 번호는 한 과제에만 넣는다. 신화 내용을 말하는 문장은 빠짐없이 넣는다.
- 맞는지 틀린지 미리 판정하지 않는다. brief 에 네 판단을 쓰지 않는다."""

WORKER_PROMPT = f"""너는 대조관이다. 맡은 문장을 북유럽신화 원전인 에다의 원문과 하나씩 맞춰 본다.
- search_edda 도구로 영어로 검색한다. 검색은 최대 {SEARCH_BUDGET}번이다. 한 번에 여러 문장을 확인할 수 있는 검색어를 고른다.
- 다른 대조관이 맡은 과제는 찾지 않는다.
{RULES}
- 맡은 문장마다 판정을 하나씩 낸다. 빠뜨리지 않는다."""

REVIEW_PROMPT = f"""너는 코디네이터다. 대조관이 낸 판정마다, 근거로 든 대목을 직접 읽고 그 판정이 맞는지 확인한다.
- 대목과 바로 앞뒤 대목을 함께 준다. 근거 한 줄만 보지 말고 전체를 읽고 판단한다.
- 대목이 문장과 관계없는 내용이거나, 읽어 보니 판정이 틀렸을 때만 weak 에 넣는다.
- '{DIFFERENT}'은 대목이 문장과 어긋나는 내용을 말할 때 맞다. 대목에 그 말이 없을 뿐이면 weak 에 넣는다.
- 이름 표기 차이(Odin/Othin, Loki/Loke)나 말투는 문제가 아니다. 대체로 뒷받침하면 넘어간다."""

WRITE_PROMPT = f"""너는 코디네이터다. 판정표를 보고, 처음 글을 원전 에다에 맞게 한국어로 고쳐 쓴다.
- '{FOUND}' 문장은 살리고, '{DIFFERENT}' 문장은 이유에 적힌 원전 내용으로 바꾼다. '{UNSURE}' 문장은 쓰지 않는다.
- 판정표에 있는 내용만 쓴다. 새 사실을 더하지 않는다.
- 쉬운 해요체로, 겹치는 말은 합쳐서 자연스럽게 잇는다. 문장마다 근거가 된 문장 번호를 numbers 에 넣는다."""


PROOF_PROMPT = """너는 코디네이터다. 고쳐 쓴 글을 한 줄씩, 근거가 된 판정 이유와 에다 대목에 맞춰 보고 뜻이 달라진 줄을 찾는다.
- 일이 일어난 순서, 누가 누구에게 했는지, 가족 관계, 이름, 수, 맞다와 아니다가 뒤집히지 않았는지 본다.
- 뜻이 달라진 줄만 wrong 에 넣고, 그 줄만 바로잡는다. 근거에 있는 내용만 쓰고 새 사실을 더하지 않는다.
- 말투, 이름 표기 차이, 줄여 쓴 것은 문제가 아니다. 맞는 줄은 넣지 않는다."""


def ask(schema, system: str, user: str):
    """코디네이터에게 묻고, 정해진 형식의 답과 쓴 토큰을 돌려준다."""
    out = chat(LEAD_MODEL).with_structured_output(schema, include_raw=True).invoke(
        [{"role": "system", "content": system}, {"role": "user", "content": user}])
    if out["parsed"] is None:
        raise ValueError(f"코디네이터의 답을 읽지 못했다: {out['parsing_error']}")
    return out["parsed"], (out["raw"].usage_metadata or {}).get("total_tokens", 0)


def span(state, name: str, begin: float, **extra) -> dict:
    return {"name": name, "begin": round(begin - state["started"], 1), "end": round(time.time() - state["started"], 1), **extra}


def plan(state: TeamState) -> dict:
    """① 기획: 문장을 인물이나 이야기별 과제로 묶는다."""
    t0 = time.time()
    sentences = split_sentences(state["text"])
    if not sentences:
        raise ValueError("판정할 문장이 없다")
    listing = "\n".join(f"{n}. {s}" for n, s in enumerate(sentences, 1))
    p, used = ask(Plan, PLAN_PROMPT, listing)
    valid, taken, tasks = set(range(1, len(sentences) + 1)), set(), []
    for t in p.tasks[:MAX_TASKS]:
        numbers = [n for n in dict.fromkeys(t.numbers) if n in valid - taken]
        taken |= set(numbers)
        if numbers:
            tasks.append({"title": t.title, "brief": t.brief, "numbers": numbers})
    skipped = [n for n in p.skipped if n in valid - taken]
    lost = sorted(valid - taken - set(skipped))       # 코디네이터가 빠뜨린 문장은 코드가 마지막 과제에 넣는다
    if lost:
        if not tasks:
            tasks.append({"title": "문장 대조", "brief": "문장을 에다 원문과 맞춰 본다.", "numbers": []})
        tasks[-1]["numbers"] += lost
    for i, t in enumerate(tasks):
        t["idx"] = i
    return {"sentences": sentences, "skipped": skipped, "tasks": tasks, "round": 1, "lead_tokens": used,
            "todo": [{**t, "feedback": []} for t in tasks], "times": [span(state, "기획", t0)]}


def send_workers(state: TeamState):
    """과제마다 대조관 한 명을 동시에 띄운다."""
    return [Send("checker", {
        "task": t, "claims": [{"number": n, "text": state["sentences"][n - 1]} for n in t["numbers"]],
        "others": [o["title"] for o in state["tasks"] if o["idx"] != t["idx"]],
        "feedback": t["feedback"], "round": state["round"], "started": state["started"]}) for t in state["todo"]]


class Verdicts(BaseModel):
    items: list[Verdict]


def checker(state: WorkerState) -> dict:
    """② 대조관: 맡은 문장을 에다 원문과 맞춰 본다. 실패해도 다른 대조관의 결과는 남는다."""
    t0, task = time.time(), state["task"]
    order = f"과제: {task['title']}\n지시: {task['brief']}\n\n맡은 문장\n" + "\n".join(f"{c['number']}. {c['text']}" for c in state["claims"])
    if state["others"]:
        order += "\n\n다른 대조관이 맡은 과제: " + ", ".join(state["others"])
    if state["feedback"]:
        order += "\n\n두 번째로 맡는 일이다. 아래를 보고 다시 찾는다.\n" + "\n".join(state["feedback"])
    work = {"idx": task["idx"], "title": task["title"], "round": state["round"], "order": order,
            "items": [], "queries": [], "tokens": 0, "error": ""}
    try:
        agent = create_agent(
            chat(WORKER_MODEL), tools=[search_edda], system_prompt=WORKER_PROMPT, response_format=ToolStrategy(Verdicts),
            middleware=[ToolCallLimitMiddleware(tool_name="search_edda", run_limit=SEARCH_BUDGET)])
        result = agent.invoke({"messages": [{"role": "user", "content": order}]}, {"recursion_limit": 40})
        mine = {c["number"] for c in state["claims"]}
        work["queries"], work["tokens"] = searches_of(result["messages"]), tokens_of(result["messages"])   # 아래에서 실패해도 쓴 만큼은 남긴다
        work["items"] = [v.model_dump() for v in result["structured_response"].items if v.number in mine]
    except Exception as e:
        work["error"] = f"{type(e).__name__}: {e}"[:300]
    return {"works": [work], "times": [span(state, f"대조관 {task['idx'] + 1}", t0, title=task["title"], round=state["round"])]}


def latest(state: TeamState) -> dict:
    """문장 번호마다 가장 나중에 나온 판정."""
    out = {}
    for w in sorted(state["works"], key=lambda w: w["round"]):
        for v in w["items"]:
            out[v["number"]] = {**v, "round": w["round"], "worker": w["idx"] + 1}
    return out


def review(state: TeamState) -> dict:
    """③ 점검: 근거 문장이 원문에 있는지는 코드가, 판정을 뒷받침하는지는 코디네이터가 대목을 읽고 본다.
    '확인 필요'는 한 번만 더 찾아보게 한다."""
    t0, now = time.time(), latest(state)
    checking = [n for t in state["todo"] for n in t["numbers"]]
    problems = [{"round": state["round"], "number": n, "by": "코드", "why": why}
                for n in checking if (why := check_by_code(now.get(n)))]
    bad = {p["number"] for p in problems}
    readable = [now[n] for n in checking if n not in bad and now[n]["verdict"] != UNSURE]
    used = 0
    if readable:
        r, used = ask(Review, REVIEW_PROMPT, "\n\n".join(
            f"문장 {v['number']}: {state['sentences'][v['number'] - 1]}\n판정: {v['verdict']}\n이유: {v['reason']}\n근거 한 줄({v['passage_id']}): {v['quote']}\n대목:\n{edda.around(v['passage_id'])}"
            for v in readable))
        allowed = {v["number"] for v in readable}
        problems += [{"round": state["round"], "number": w.number, "by": "코디네이터", "why": w.why} for w in r.weak if w.number in allowed]
    bad = {p["number"]: p["why"] for p in problems}
    out = {"problems": problems, "lead_tokens": used, "times": [span(state, "점검", t0, round=state["round"])]}
    # 찾지 못했다는 판정은 틀린 것이 아니므로 problems 에 적지 않고, 다른 검색어로 한 번 더 찾게 한다
    unsure = [n for n in checking if n not in bad and now[n]["verdict"] == UNSURE]
    if (bad or unsure) and state["round"] <= MAX_RETRY:
        todo = []
        for t in state["tasks"]:
            numbers = [n for n in t["numbers"] if n in bad or n in unsure]
            if numbers:
                tried = [q for w in state["works"] if w["idx"] == t["idx"] for q in w["queries"]]
                notes = [f"{n}번: {bad[n]}" if n in bad else f"{n}번: 근거를 찾지 못했다. 다른 낱말로 한 번 더 찾는다" for n in numbers]
                todo.append({**t, "numbers": numbers, "feedback": notes + ["이미 써 본 검색어: " + " / ".join(tried)]})
        return {**out, "todo": todo, "round": state["round"] + 1}
    # 다시 맡겨도 통과하지 못한 판정은 코드가 '확인 필요'로 바꾼다
    verdicts = []
    for n in sorted(n for t in state["tasks"] for n in t["numbers"]):
        v = now.get(n) or {"number": n, "round": state["round"], "worker": 0, "verdict": UNSURE, "passage_id": "", "quote": "", "reason": "대조관이 판정을 내지 못했어요."}
        if n in bad:
            v = {**v, "verdict": UNSURE, "reason": f"점검을 통과하지 못했어요. {bad[n]}"}
        if v["verdict"] == UNSURE:
            v = {**v, "passage_id": "", "quote": ""}
        verdicts.append(v)
    return {**out, "todo": [], "verdicts": verdicts}


def after_review(state: TeamState):
    return send_workers(state) if state["todo"] else "synthesize"


def synthesize(state: TeamState) -> dict:
    """④ 종합: 판정표에 맞춰 글을 고쳐 쓴다. 근거가 없는 문장은 코드가 뺀다."""
    t0 = time.time()
    solid = {v["number"] for v in state["verdicts"] if v["verdict"] != UNSURE}
    if not solid:
        return {"rewrite": [], "times": [span(state, "종합", t0)]}
    table = "\n".join(f"{v['number']}. {state['sentences'][v['number'] - 1]}\n   {v['verdict']} / {v['reason']} / 원문: {v['quote']}" for v in state["verdicts"])
    r, used = ask(Rewrite, WRITE_PROMPT, table)
    lines = [{"text": l.text, "numbers": [n for n in l.numbers if n in solid]} for l in r.lines]
    return {"rewrite": [l for l in lines if l["numbers"]], "lead_tokens": used, "times": [span(state, "종합", t0)]}


def proofread(state: TeamState) -> dict:
    """⑤ 글 점검: 고쳐 쓴 글을 근거와 다시 맞춰 보고, 뜻이 달라진 줄만 바로잡는다. 한 번만 한다."""
    t0, lines, by = time.time(), state["rewrite"], {v["number"]: v for v in state["verdicts"]}
    if not lines:
        return {"fixes": []}
    parts = []
    for i, l in enumerate(lines, 1):
        basis = "\n".join(f"  - 처음 문장: {state['sentences'][n - 1]} / {by[n]['verdict']} / {by[n]['reason']} / 대목 {by[n]['passage_id']}" for n in l["numbers"])
        parts.append(f"{i}번 줄: {l['text']}\n{basis}")
    passages = dict.fromkeys(by[n]["passage_id"] for l in lines for n in l["numbers"])
    try:
        p, used = ask(Proof, PROOF_PROMPT, "\n".join(parts) + "\n\n대목과 바로 앞뒤\n" + "\n\n".join(f"<{i}>\n{edda.around(i)}" for i in passages))
    except Exception as e:          # 점검이 실패해도 고쳐 쓴 글은 그대로 남긴다
        return {"fixes": [], "times": [span(state, "글 점검", t0, error=f"{type(e).__name__}: {e}"[:300])]}
    new, fixes = [dict(l) for l in lines], {}
    for f in p.wrong:               # 없는 줄, 빈 문장, 바뀐 것이 없는 답은 코드가 버린다
        text = f.text.strip()
        if 1 <= f.line <= len(lines) and f.line not in fixes and text and text != lines[f.line - 1]["text"]:
            fixes[f.line] = {"line": f.line, "before": lines[f.line - 1]["text"], "after": text, "why": f.why}
            new[f.line - 1]["text"] = text
    return {"rewrite": new, "fixes": [fixes[i] for i in sorted(fixes)], "lead_tokens": used, "times": [span(state, "글 점검", t0)]}


def build():
    g = StateGraph(TeamState)
    g.add_node("plan", plan)
    g.add_node("checker", checker)
    g.add_node("review", review)
    g.add_node("synthesize", synthesize)
    g.add_node("proofread", proofread)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", send_workers, ["checker"])
    g.add_edge("checker", "review")
    g.add_conditional_edges("review", after_review, ["checker", "synthesize"])
    g.add_edge("synthesize", "proofread")
    g.add_edge("proofread", END)
    return g.compile()


TEAM = build()


def run_team(text: str, on_step: Callable[[str, dict], None] | None = None) -> dict:
    """글 하나를 대조한다. on_step 을 주면 노드가 끝날 때마다 불러 화면을 갱신할 수 있다."""
    state = {"text": text, "started": time.time(), "works": [], "problems": [], "times": [], "lead_tokens": 0}
    final = dict(state)
    for mode, data in TEAM.stream(state, stream_mode=["updates", "values"]):
        if mode == "values":
            final = data
        elif on_step:
            for node, update in data.items():
                on_step(node, update)
    for v in final["verdicts"]:
        v["place"] = edda.BY_ID[v["passage_id"]]["place"] if v["passage_id"] else ""
        v["book"] = edda.BY_ID[v["passage_id"]]["book"] if v["passage_id"] else ""
    final["seconds"] = round(time.time() - state["started"], 1)
    final["searches"] = sum(len(w["queries"]) for w in final["works"])
    final["tokens"] = final["lead_tokens"] + sum(w["tokens"] for w in final["works"])
    return final


if __name__ == "__main__":
    out = run_team(" ".join(sys.argv[1:]) or "토르의 망치 이름은 묠니르다. 로키는 오딘이 입양한 아들이다.",
                   lambda node, _: print("·", node, flush=True))
    for t in out["tasks"]:
        print(f"과제 {t['idx'] + 1}. {t['title']} {t['numbers']}")
    for v in out["verdicts"]:
        print(f"{v['number']}. [{v['verdict']}] {out['sentences'][v['number'] - 1]}\n   {v['reason']}\n   “{v['quote']}” ({v['place']})")
    for p in out["problems"]:
        print("점검에서 걸림:", p)
    print("고쳐 쓴 글:", " ".join(l["text"] for l in out["rewrite"]))
    for f in out["fixes"]:
        print(f"글 점검에서 바로잡음: {f['before']} → {f['after']} ({f['why']})")
    print(f"검색 {out['searches']}번, 토큰 {out['tokens']:,}, {out['seconds']}초")
