"""에다 원문 검색(BM25)과 근거 문장 대조. 외부 패키지를 쓰지 않는다."""
import json
import math
import re
from collections import Counter
from pathlib import Path

PASSAGES = json.loads((Path(__file__).parent / "data" / "edda.json").read_text(encoding="utf-8"))
BY_ID = {p["id"]: p for p in PASSAGES}

# 두 번역본은 같은 이름을 다르게 적는다. 한쪽으로만 찾아도 둘 다 나오게 묶는다
ALIASES = [
    "odin othin", "loki loke", "mjollnir mjolnir mjolner", "balder baldr", "midgard mithgarth", "asgard asgarth",
    "valhalla valhall valhal", "heimdall heimdal", "bifrost bilrost", "fenrir fenris wolf", "yggdrasil ygdrasil",
    "jormungand jormungandr serpent", "hod hoth hoder", "tyr tyrs", "njord njorth", "frey freyr", "freyja freyia",
    "skadi skathi skade", "farbauti farbaute", "angrboda angerboda angrbotha", "sigyn sygin", "sleipnir sleipner",
    "mimir mimer", "brokk brok", "sindri sindre", "gungnir gungner", "draupnir draupner", "surt surtr",
    "niflheim niflhel", "jotunheim jotunheims", "idun ithun", "frigg frigga", "jord jorth", "vali vale", "vidar vithar",
    "valkyrie valkyries valkyrs", "ragnarok twilight", "thrym thrymr", "hrungnir hrungner", "geirrod geirrth geirrodr",
    "dwarf dwarfs dwarves", "rune runes", "mistletoe mistletoes", "ymir ymer", "hymir hymer", "aesir asas asa",
    "vanir vans wanes", "megingjord girdle belt", "gauntlet gauntlets gloves glove", "smith smithy forge forged",
]
SAME = {}
for group in ALIASES:
    for word in group.split():
        SAME[word] = set(group.split())
STOP = set("the a an and or of to in on is was were are be by for with that this it he she his her they them their as at from who whom which did do does not".split())


def words(text: str) -> list[str]:
    found = re.findall(r"[a-zà-öø-ÿæœöø]+", text.lower().replace("’", "'"))
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in found if w not in STOP]


DOCS = [Counter(words(f"{p['place']} {p['speaker']} {p['text']}")) for p in PASSAGES]
LENGTH = [sum(d.values()) for d in DOCS]
AVERAGE = sum(LENGTH) / len(LENGTH)
SEEN_IN = Counter(w for d in DOCS for w in d)


def search(query: str, k: int = 5) -> list[dict]:
    """질의와 가장 가까운 대목 k 개. 이름은 다른 표기까지 함께 찾는다."""
    groups = []
    for raw in dict.fromkeys(re.findall(r"[a-zà-öø-ÿæœöø]+", query.lower())):
        if raw not in STOP:
            groups.append({w for same in SAME.get(raw, {raw}) for w in words(same)})
    scores = []
    for i, doc in enumerate(DOCS):
        total = 0.0
        for group in groups:
            tf = sum(doc[w] for w in group)
            if tf:
                df = max(SEEN_IN[w] for w in group)
                idf = math.log(1 + (len(DOCS) - df + 0.5) / (df + 0.5))
                total += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * LENGTH[i] / AVERAGE))
        if total:
            scores.append((total, -i))
    return [PASSAGES[-i] for _, i in sorted(scores, reverse=True)[:k]]


def plain(text: str) -> str:
    """대소문자, 따옴표, 문장부호, 빈칸 차이를 없앤다. 단어가 다르면 다른 문장으로 남는다."""
    return " ".join(re.findall(r"[a-z0-9à-öø-ÿæœ]+", re.sub(r"[’'‘]", "", text.lower())))


def quote_exists(quote: str, passage_id: str) -> bool:
    """근거 문장이 그 대목에 글자 그대로 있는지. 네 단어보다 짧으면 근거로 치지 않는다."""
    q = plain(quote)
    return passage_id in BY_ID and len(q.split()) >= 4 and q in plain(BY_ID[passage_id]["text"])


INDEX = {p["id"]: i for i, p in enumerate(PASSAGES)}


def around(passage_id: str) -> str:
    """그 대목과 바로 앞뒤 대목. '그녀', '그것'이 누구인지 앞뒤를 읽어야 알 수 있을 때가 많다."""
    i = INDEX[passage_id]
    near = [p for p in PASSAGES[max(0, i - 1):i + 2] if p["book"] == PASSAGES[i]["book"]]
    return "\n".join(f"[{p['id']}] {p['text']}" for p in near)
