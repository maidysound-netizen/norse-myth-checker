"""모델을 부르지 않고 팀의 규칙을 시험한다. 실행: python test_team.py  (토큰을 쓰지 않는다)

코디네이터와 대조관의 답을 정해 두고, 코드로 막는 것들이 정말 막는지 본다.
"""
import os

os.environ.setdefault("OPENAI_API_KEY", "test")   # 모델 객체를 만들 때만 필요하다. 실제로 부르지 않는다

from types import SimpleNamespace

import graph
from common import DIFFERENT, FOUND, MAX_RETRY, MAX_TASKS, UNSURE, split_sentences

REAL = {"verdict": FOUND, "passage_id": "P0076", "quote": "when he girds himself with it his strength is doubled", "reason": "원전에 나온다"}
FAKE = {**REAL, "quote": "Thor bought the belt at a market in Asgard"}


def run(text, tasks, answer, weak=(), wrong=()):
    """answer(과제 제목, 바퀴, 문장 번호) 가 대조관의 답이다. 예외를 내면 그 대조관이 실패한 것이다.
    wrong 은 글 점검의 답 [(줄, 바로잡은 문장)] 이고, 예외를 넣으면 글 점검이 실패한다."""
    calls = []

    def ask(schema, system, user):
        if schema is graph.Plan:
            return graph.Plan(tasks=[graph.Task(title=t, brief="", numbers=n) for t, n in tasks], skipped=[]), 10
        if schema is graph.Review:
            return graph.Review(weak=[graph.Weak(number=n, why="대목이 다르다") for n in weak]), 10
        if schema is graph.Proof:
            if isinstance(wrong, Exception):
                raise wrong
            return graph.Proof(wrong=[graph.Fix(line=i, why="순서가 다르다", text=t) for i, t in wrong]), 10
        return graph.Rewrite(lines=[graph.Line(text=f"{n}번 문장", numbers=[n]) for n in range(1, 30)]), 10

    def create_agent(*_, **__):
        def invoke(message, _config):
            order = message["messages"][0]["content"]
            title = order.split("\n")[0].removeprefix("과제: ")
            again = 2 if "두 번째로 맡는 일이다" in order else 1
            numbers = [int(l.split(".")[0]) for l in order.split("맡은 문장\n")[1].split("\n\n")[0].split("\n")]
            calls.append((title, again, numbers))
            items = [graph.Verdict(number=n, **a) for n in numbers if (a := answer(title, again, n))]
            return {"structured_response": SimpleNamespace(items=items), "messages": []}
        return SimpleNamespace(invoke=invoke)

    old = graph.ask, graph.create_agent
    graph.ask, graph.create_agent = ask, create_agent
    try:
        return graph.run_team(text), calls
    finally:
        graph.ask, graph.create_agent = old


def by_number(out):
    return {v["number"]: v for v in out["verdicts"]}


TEXT = "토르는 허리띠를 맨다. 로키는 거인의 아들이다. 오딘은 눈이 하나다."
SPLIT = [("토르", [1]), ("로키", [2]), ("오딘", [3])]


def test_failed_worker_does_not_stop_the_team():
    def answer(title, again, n):
        if title == "로키":
            raise RuntimeError("일부러 낸 오류")
        return REAL
    out, calls = run(TEXT, SPLIT, answer)
    got = by_number(out)
    assert got[1]["verdict"] == got[3]["verdict"] == FOUND
    assert got[2]["verdict"] == UNSURE
    assert sum(t == "로키" for t, _, _ in calls) == 1 + MAX_RETRY
    assert [w["error"] for w in out["works"] if w["title"] == "로키"][0].startswith("RuntimeError")


def test_fake_quote_is_sent_back_and_fixed():
    out, calls = run(TEXT, SPLIT, lambda title, again, n: FAKE if title == "토르" and again == 1 else REAL)
    assert by_number(out)[1]["verdict"] == FOUND
    assert [c for c in calls if c[1] == 2] == [("토르", 2, [1])], "걸린 문장만 다시 맡겨야 한다"
    assert [p["by"] for p in out["problems"]] == ["코드"]


def test_fake_quote_twice_becomes_unsure_and_leaves_the_text():
    out, calls = run(TEXT, SPLIT, lambda title, again, n: FAKE if title == "토르" else REAL)
    assert by_number(out)[1]["verdict"] == UNSURE and by_number(out)[1]["quote"] == ""
    assert len(calls) == 3 + MAX_RETRY
    assert all(1 not in line["numbers"] for line in out["rewrite"]), "근거 없는 문장은 고쳐 쓴 글에 없어야 한다"


def test_lead_can_send_work_back_only_once():
    out, calls = run(TEXT, SPLIT, lambda *_: {**REAL, "verdict": DIFFERENT}, weak=[2])
    assert by_number(out)[2]["verdict"] == UNSURE
    assert len(calls) == 3 + MAX_RETRY


def test_plan_is_repaired_by_code():
    tasks = [(f"과제{i}", [1, 99]) for i in range(MAX_TASKS + 3)]     # 과제가 너무 많고, 번호가 겹치고, 없는 번호가 있다
    out, _ = run(TEXT, tasks, lambda *_: REAL)
    assert len(out["tasks"]) <= MAX_TASKS
    assert sorted(n for t in out["tasks"] for n in t["numbers"]) == [1, 2, 3], "빠진 문장은 코드가 넣어야 한다"


def test_missing_verdict_is_noticed():
    out, _ = run(TEXT, SPLIT, lambda title, again, n: None if title == "오딘" else REAL)
    assert by_number(out)[3]["verdict"] == UNSURE


def test_proofread_fixes_only_the_wrong_line():
    out, _ = run(TEXT, SPLIT, lambda *_: REAL, wrong=[(2, "바로잡은 문장")])
    assert [l["text"] for l in out["rewrite"]] == ["1번 문장", "바로잡은 문장", "3번 문장"]
    assert [l["numbers"] for l in out["rewrite"]] == [[1], [2], [3]], "근거 번호는 그대로여야 한다"
    assert [(f["line"], f["before"], f["after"]) for f in out["fixes"]] == [(2, "2번 문장", "바로잡은 문장")]


def test_proofread_ignores_broken_answers():
    out, _ = run(TEXT, SPLIT, lambda *_: REAL, wrong=[(0, "없는 줄"), (99, "없는 줄"), (1, "  "), (3, "3번 문장"), (2, "먼저"), (2, "나중")])
    assert [l["text"] for l in out["rewrite"]] == ["1번 문장", "먼저", "3번 문장"]
    assert len(out["fixes"]) == 1


def test_failed_proofread_keeps_the_text():
    out, _ = run(TEXT, SPLIT, lambda *_: REAL, wrong=RuntimeError("일부러 낸 오류"))
    assert [l["text"] for l in out["rewrite"]] == ["1번 문장", "2번 문장", "3번 문장"] and out["fixes"] == []
    assert [t["error"] for t in out["times"] if t["name"] == "글 점검"][0].startswith("RuntimeError")


def test_long_text_is_cut():
    assert len(split_sentences("토르는 힘이 세다. " * 50)) == 20


if __name__ == "__main__":
    tests = {k: f for k, f in globals().items() if k.startswith("test_")}
    for name, f in tests.items():
        f()
        print("통과", name)
    print(f"{len(tests)}개 모두 통과")
