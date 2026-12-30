"""팀과 단일 에이전트가 함께 쓰는 것: 모델, 판정 형식, 검색 도구, 코드 점검."""
import re
from typing import Literal

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

import edda

LEAD_MODEL = "gpt-5.6-terra"     # 코디네이터와 단일 에이전트
WORKER_MODEL = "gpt-5.6-luna"    # 대조관

MAX_SENTENCES = 20      # 한 번에 받는 문장 수
MAX_TASKS = 4           # 대조관 최대 인원
SEARCH_BUDGET = 6       # 대조관 한 명이 한 번 맡을 때 검색할 수 있는 횟수
MAX_RETRY = 1           # 다시 맡기는 횟수
HITS = 5                # 검색 한 번에 돌려주는 대목 수

FOUND, DIFFERENT, UNSURE = "원전에 있음", "원전과 다름", "확인 필요"


def chat(model: str) -> ChatOpenAI:
    # use_responses_api=True: gpt-5.6 모델은 Responses API 로 불러야 추론과 도구 호출을 함께 쓸 수 있다
    return ChatOpenAI(model=model, use_responses_api=True, timeout=180, max_retries=3)


def split_sentences(text: str, limit: int | None = MAX_SENTENCES) -> list[str]:
    """입력 글을 문장으로 나눈다. 문장 번호가 주장 번호가 된다."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3][:limit]


@tool
def search_edda(query: str) -> str:
    """운문 에다와 산문 에다의 영어 번역본에서 질의와 가까운 대목을 찾는다. 질의는 영어 낱말로 쓴다. 예: "Loki father Farbauti"."""
    hits = edda.search(query, HITS)
    if not hits:
        return "찾은 대목이 없다."
    return "\n\n".join(
        f"[{p['id']}] {p['book']} · {p['place']}" + (f" · 말하는 이: {p['speaker']}" if p["speaker"] else "") + f"\n{p['text']}"
        for p in hits
    )


class Verdict(BaseModel):
    number: int = Field(description="문장 번호")
    verdict: Literal["원전에 있음", "원전과 다름", "확인 필요"]
    passage_id: str = Field(description="근거 대목 번호 하나만. 예: V0029. 확인 필요면 빈 문자열")
    quote: str = Field(description="그 대목에서 글자 그대로 옮긴 영어 원문 한 줄(4~30단어). 가장 결정적인 줄을 고르고, 줄이거나 고치지 않는다. 확인 필요면 빈 문자열")
    reason: str = Field(description="판정 이유를 쉬운 한국어 한 문장으로. 원전에서는 어떻게 나오는지를 쓴다")


RULES = f"""판정은 셋 중 하나다.
- {FOUND}: 문장의 내용이 에다 원문에 나온다. 그것을 보여 주는 원문 한 줄이 있어야 한다.
- {DIFFERENT}: 에다가 그 문장과 어긋나게 말한다. 어긋나는 내용을 보여 주는 원문 한 줄이 있어야 한다.
- {UNSURE}: 검색해도 맞는지 틀린지 보여 주는 원문을 찾지 못했다. 원문에 안 나온다는 것만으로 '{DIFFERENT}'이라고 하지 않는다.
문장의 일부만 맞으면 '{DIFFERENT}'으로 하고, 어긋나는 부분의 원문을 붙인다.
기억으로 판정하지 않는다. 검색으로 읽은 대목만 근거로 쓴다."""


def check_by_code(item: dict | None) -> str:
    """판정 하나를 코드로 점검한다. 문제가 없으면 빈 문자열, 있으면 무엇이 문제인지 돌려준다."""
    if item is None:
        return "판정이 빠졌다"
    if item["verdict"] == UNSURE:
        return ""
    if item["passage_id"] not in edda.BY_ID:
        return f"대목 번호 '{item['passage_id']}'가 에다에 없다"
    if not edda.quote_exists(item["quote"], item["passage_id"]):
        return f"근거 문장이 {item['passage_id']} 대목에 글자 그대로 없다"
    return ""


def tokens_of(messages) -> int:
    return sum((getattr(m, "usage_metadata", None) or {}).get("total_tokens", 0) for m in messages)


def searches_of(messages) -> list[str]:
    """실제로 실행된 검색어. 횟수 제한에 막힌 호출은 빼고 센다."""
    ran = {m.tool_call_id for m in messages if m.type == "tool" and m.name == "search_edda" and m.status != "error"}
    return [c["args"].get("query", "") for m in messages if m.type == "ai" for c in m.tool_calls if c["id"] in ran]
