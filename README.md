# 북유럽신화 대조관

북유럽신화를 소개하는 글을 넣으면, 대조관 에이전트들이 문장마다 원전 『에다』를 찾아 맞춰 보고, 근거가 된 원문 한 줄을 붙인 뒤 글을 원전에 맞게 고쳐 써요.

과제 보고서는 [REPORT.md](REPORT.md)에 있어요.

## 실행하기

Python 3.13과 OpenAI API 키가 필요해요. 키는 저장소에 넣지 말고 환경 변수로만 주세요.

```bash
pip install -r requirements.txt
```

```bash
export OPENAI_API_KEY=여기에_키
```

```bash
python app.py
```

브라우저에서 http://127.0.0.1:8777 을 열어요. 키가 없어도 저장된 예시 결과와 비교 화면은 볼 수 있어요.

규칙 시험 10개는 키 없이 돌아가요.

```bash
python test_team.py
```

비교를 다시 돌리려면 입력 이름(`movie`, `game`, `treasure`, `small`)과 회차를 적어요. 키가 필요하고, `output/runs/`에 있는 같은 이름의 기록을 덮어써요.

```bash
python compare.py run movie 1
```

글 점검만 저장된 기록에 해 보려면 이렇게 해요. 키가 필요해요. `output/runs/`의 기록은 그대로 두고, `output/proof/`에 있는 같은 이름의 결과를 덮어써요.

```bash
python compare.py proof game 1
```

## 파일

| 파일 | 하는 일 |
|---|---|
| `graph.py` | 대조관 팀 (기획 → 대조관 → 점검 → 종합 → 글 점검) |
| `baseline.py` | 비교 대상인 단일 에이전트 |
| `compare.py` | 같은 입력으로 둘을 돌리고 채점 |
| `app.py`, `web/` | 데모 화면 |
| `web/replay.html` | 첫 화면에 넣은 49초 재현. `output/demo-run.json` 한 번의 기록을 코기블린이 장면마다 보여 줘요. 마지막 비교 장면은 `output/runs/`의 합계예요 |
| `web/race.html` | 비교 화면에 넣은 코기블린 경주. 저장된 기록의 시간과 횟수에 맞춰 움직이고, 검색 하나하나의 때는 고르게 나눠 그렸어요 |
| `web/cogiblin.png` | 재현과 경주에 나오는 코기블린 그림. 코기블린은 코기와 고블린을 섞은 캐릭터이고, AI 그림 도구로 만든 그림을 도트로 줄인 것이 들어 있어요 |
| `common.py` | 상한 숫자, 판정 형식, 검색 도구, 코드 점검 |
| `edda.py` | 에다 검색과 원문 확인 |
| `build_edda.py` | 원전 텍스트를 대목으로 나눠 `data/edda.json`을 만드는 코드 |
| `test_team.py` | 모델을 부르지 않는 규칙 시험 10개 |
| `data/inputs.json` | 비교에 쓴 입력과 정답표 |
| `output/runs/` | 비교 실행 기록 (글 점검을 넣기 전) |
| `output/proof/` | 위 기록의 글에 글 점검만 해 본 결과 |
| `output/demo-run.json`, `output/*.png` | 데모를 눌러 본 기록과 화면 (글 점검을 넣기 전) |
| `output/first-try/` | 점검 방식을 고치기 전의 기록(`game-1`, `movie-1`, `small-1`)과 고친 뒤 시험한 기록(`game-dev`, `movie-dev`) |

## 원전

- 운문 에다: *The Poetic Edda*, Henry Adams Bellows 옮김, [Project Gutenberg #73533](https://www.gutenberg.org/ebooks/73533)
- 산문 에다: *The Younger Edda*, Rasmus B. Anderson 옮김, [Project Gutenberg #18947](https://www.gutenberg.org/ebooks/18947)

`data/edda.json`은 두 책의 본문을 대목으로 나눈 가공본이고, 옮긴이의 머리말과 각주는 뺐어요. 다시 만들려면 `python build_edda.py`를 실행해요. `data/source/`에 원본 텍스트가 없으면 Project Gutenberg에서 내려받아요.

원본에 적힌 발행 정보는 벨로스 번역 1923년, 앤더슨 번역 1879년이에요. 두 파일에는 [Project Gutenberg 라이선스](https://www.gutenberg.org/policy/license.html) 안내가 붙어 있고, 미국 밖에서는 그 나라의 저작권법을 확인하라고 적혀 있어요.
