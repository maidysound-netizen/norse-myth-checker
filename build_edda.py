"""에다 두 권을 대목(연, 절)별로 나눠 data/edda.json 으로 만든다. 번역자의 해설, 각주, 머리말은 버린다.

원문: Project Gutenberg #73533 『The Poetic Edda』(Henry Adams Bellows 번역),
      #18947 『The Younger Edda』(Rasmus B. Anderson 번역)
실행: python build_edda.py   (data/source 에 두 파일이 없으면 내려받는다)
"""
import json
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = HERE / "data" / "source"
FILES = {
    "poetic_edda_bellows.txt": "https://www.gutenberg.org/cache/epub/73533/pg73533.txt",
    "prose_edda_anderson.txt": "https://www.gutenberg.org/cache/epub/18947/pg18947.txt",
}
MAX_CHARS = 900   # 산문 한 대목의 최대 글자 수. 검색 결과로 여러 개를 돌려주므로 짧게 자른다


def load(name: str) -> list[str]:
    path = SOURCE / name
    if not path.exists():
        SOURCE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FILES[name], path)
    return path.read_text(encoding="utf-8").replace("\r", "").split("\n")


def tidy(text: str) -> str:
    """행 가운데의 | 표시와 줄바꿈을 지우고 빈칸을 하나로 줄인다."""
    return re.sub(r"\s+", " ", text.replace("|", " ")).strip()


def poetic() -> list[dict]:
    lines = load("poetic_edda_bellows.txt")
    end = next(i for i, l in enumerate(lines) if l.startswith("PRONOUNCING INDEX OF PROPER"))
    intros = [i for i, l in enumerate(lines[:end]) if l.strip() == "INTRODUCTORY NOTE"]
    out = []
    for n, start in enumerate(intros):
        stop = intros[n + 1] if n + 1 < len(intros) else end
        # 해설 앞에 있는 대문자 제목 두 줄: 원래 이름과 영어 이름
        heads = [l.strip() for l in lines[start - 12:start] if l.strip() and l.strip().upper() == l.strip()]
        poem = heads[-2].title() if len(heads) >= 2 else heads[-1].title()
        # 해설은 빈 줄이 다섯 번 이어지는 곳에서 끝난다
        i, blank = start + 1, 0
        while i < stop and blank < 5:
            blank = blank + 1 if not lines[i].strip() else 0
            i += 1
        notes = next((j for j in range(i, stop) if lines[j].strip() in ("NOTES", "NOTE")), stop)
        number, buf, speaker, spoken = "앞글", [], "", ""

        def flush():
            # 다음 연에서 말할 사람 표시가 앞 연 끝에 남으면 지운다
            text = re.sub(r"(\s*\([^()]*:\))+$", "", tidy(" ".join(buf)))
            if len(text) > 25:
                out.append({"book": "운문 에다", "place": f"{poem} {number}", "speaker": spoken, "text": text})

        for line in lines[i:notes]:
            s = line.strip()
            m = re.match(r"^(\d+)\.\s+(.*)", line)
            if m:
                flush()
                number, buf, spoken = m.group(1) + "연", [m.group(2)], speaker
            elif re.match(r"^[A-Z][\w’ ,]+ (spake|said|sang)( \w+)*:$", s):
                speaker = s.rsplit(" ", 1)[0]
                if buf:                       # 한 연 안에서 말하는 사람이 바뀌면 글에 남긴다
                    buf.append(f"({s})")
                spoken = spoken or speaker
            elif s and s.upper() != s:
                buf.append(s)
        flush()
    return out


def chunks(text: str) -> list[str]:
    parts, cur = [], ""
    for sentence in re.split(r"(?<=[.?!;:])\s+", text):
        if cur and len(cur) + len(sentence) > MAX_CHARS:
            parts.append(cur)
            cur = ""
        cur = f"{cur} {sentence}".strip()
    return parts + [cur] if cur else parts


def prose() -> list[dict]:
    lines = load("prose_edda_anderson.txt")
    begin = max(i for i, l in enumerate(lines[:1000]) if l.strip() == "FOREWORD.")
    end = next(i for i, l in enumerate(lines) if i > 5000 and l.strip() == "NOTES.")
    body = "\n".join(lines[begin:end])
    body = re.sub(r"\n\s*\[Footnote \d+:.*?\]\s*(?=\n)", "\n", body, flags=re.S)   # 각주
    body = re.sub(r"\[\d+\]", "", body)                                              # 각주 번호
    out, part, chapter, title, section, buf = [], "Foreword", "", "", "", []

    def flush():
        text = tidy(" ".join(buf))
        for n, piece in enumerate(chunks(text), 1):
            if len(piece) > 40:
                where = " ".join(x for x in [part, chapter, f"「{title}」" if title else "", section] if x)
                out.append({"book": "산문 에다", "place": where + (f" ({n})" if n > 1 else ""), "speaker": "", "text": piece})
        buf.clear()

    parts = {"THE FOOLING OF GYLFE.": "Gylfaginning", "BRAGE’S TALK.": "Bragaræður", "THE POETICAL DICTION.": "Skáldskaparmál"}
    for line in body.split("\n"):
        s = line.strip()
        m = re.match(r"^(\d+)\.\s+(.*)", line)
        if s in parts:
            flush(); part, chapter, title, section = parts[s], "", "", ""
        elif re.match(r"^CHAPTER [IVXL]+\.$", s):
            flush(); chapter, title, section = s[8:-1] + "장", "", ""
        elif s.startswith("AFTERWORD"):
            flush(); chapter, title, section = "Afterword", "", ""
        elif s and s == s.upper() and re.search(r"[A-ZÆ]{3}", s):
            flush(); title, section = ("" if s.startswith(("TO ", "EXTRACTS", "FOREWORD")) else s.strip(".").title()), ""
        elif m:
            flush(); section = m.group(1) + "절"; buf.append(m.group(2))
        elif s:
            buf.append(s)
    flush()
    return out


if __name__ == "__main__":
    rows = []
    for prefix, items in (("V", poetic()), ("P", prose())):
        for n, item in enumerate(items, 1):
            rows.append({"id": f"{prefix}{n:04d}", **item})
    (HERE / "data" / "edda.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    for book in ("운문 에다", "산문 에다"):
        mine = [r for r in rows if r["book"] == book]
        print(book, len(mine), "대목", f"{sum(len(r['text']) for r in mine):,}자")
