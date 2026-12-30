"""비교 대상: 같은 도구와 팀이 실제로 쓴 만큼의 검색 횟수를 받은 에이전트 하나. 모델은 코디네이터와 같은 큰 모델이다."""
import time

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field

import edda
from common import (DIFFERENT, FOUND, LEAD_MODEL, RULES, UNSURE, Verdict, chat, check_by_code, search_edda, searches_of,
                    split_sentences, tokens_of)


class Line(BaseModel):
    text: str = Field(description="고쳐 쓴 문장 하나. 문장 번호는 글에 쓰지 않는다")
    numbers: list[int] = Field(description="근거가 된 판정의 문장 번호")


class Answer(BaseModel):
    items: list[Verdict]
    rewrite: list[Line]


PROMPT = """너는 혼자 일하는 북유럽신화 대조관이다. 번호가 붙은 문장을 원전인 에다의 원문과 하나씩 맞춰 보고, 글을 원전에 맞게 고쳐 쓴다.
- search_edda 도구로 영어로 검색한다. 검색은 최대 {budget}번이다. 한 번에 여러 문장을 확인할 수 있는 검색어를 고른다.
{rules}
- 신화 내용을 말하는 문장마다 판정을 하나씩 낸다. 빠뜨리지 않는다.
고쳐 쓸 때
- '{found}' 문장은 살리고, '{different}' 문장은 원전 내용으로 바꾼다. '{unsure}' 문장은 쓰지 않는다.
- 판정에 있는 내용만 쉬운 해요체로 쓴다. 겹치는 말은 합쳐서 자연스럽게 잇는다."""


def run_single(text: str, budget: int) -> dict:
    t0, sentences = time.time(), split_sentences(text)
    agent = create_agent(
        chat(LEAD_MODEL), tools=[search_edda], response_format=ToolStrategy(Answer),
        system_prompt=PROMPT.format(budget=budget, rules=RULES, found=FOUND, different=DIFFERENT, unsure=UNSURE),
        middleware=[ToolCallLimitMiddleware(tool_name="search_edda", run_limit=budget)])
    result = agent.invoke({"messages": [{"role": "user", "content": "\n".join(f"{n}. {s}" for n, s in enumerate(sentences, 1))}]},
                          {"recursion_limit": 100})
    answer, verdicts = result["structured_response"], {}
    for v in answer.items:
        if 1 <= v.number <= len(sentences):
            v = v.model_dump()
            verdicts[v["number"]] = {**v, "place": edda.BY_ID.get(v["passage_id"], {}).get("place", ""), "problem": check_by_code(v)}
    queries = searches_of(result["messages"])
    return {"sentences": sentences, "verdicts": [verdicts[n] for n in sorted(verdicts)], "rewrite": [l.model_dump() for l in answer.rewrite],
            "queries": queries, "searches": len(queries), "budget": budget, "tokens": tokens_of(result["messages"]),
            "seconds": round(time.time() - t0, 1)}
