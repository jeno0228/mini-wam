# 개발일지

## Motivation

논문 스터디에서 VLA 관련 논문들을 읽다가, VLA가 어떻게 미래를 상상하는지 궁금해져서 LingBot-VA 논문을 읽었다.

LingBot-VA의 핵심 아이디어는 미래를 상상하고(world model), 그 상상으로 행동하고, 실제 관측으로 계속 바로잡는 것(closed-loop)이다.
이를 데스크탑 환경에서도 직접 만들어보고 검증하고자 했다.

여기서 핵심은 world modeling이다.
사양 문제로 mini-wam에는 vision과 language가 없으며, 영상 대신 벡터를 사용한다.

## 규칙

- 스터디용 프로젝트이므로 AI는 자유롭게 사용하되, 핵심 내용은 직접 구현을 시도하고 최소한 이해하고 넘어간다.

## 1. 환경 세팅

- 한 것: 가상환경 세팅. 프로젝트에 맞는 Python과 PyTorch 버전으로 맞춤.
- 문제: PowerShell로 만든 `requirements.txt`가 UTF-16으로 저장됨 → Git이 바이너리 파일로 인식함.
- 해결: `Out-File -Encoding utf8`로 다시 생성함.

## 2. 데이터 수집

- 한 것: `collect_data.py`, `inspect_data.py` 작성. 랜덤 행동으로 (s, a, s') 5만 개를 수집하고 데이터 통계를 확인함.
- 문제: `OBS_NAMES`에서 쉼표를 누락함 → 에러 없이 문자열이 자동으로 합쳐져서 이름표가 밀림.
- 해결: 쉼표를 수정하고 `assert` 문을 추가함.
- 발견: qvel의 표준편차가 target보다 90배 이상 커서, 정규화가 필요할 것 같음.
- 비고: 인공지능과 자율주행 수업 과제에서 영감을 받아 scripts 폴더에서 argparse를 사용해봄.


## 3. world model 학습

- 한 것: `(s, a) -> s' - s`를 예측하는 MLP를 학습하고, baseline과 비교한다.
- 비고: 아직 미래를 예측하는 단계는 아님. 다음 단계에서 확인할 예정

## 4. open loop vs 1-step 오차 실험

- 한것: 같은 test 에피소드에서, 실제로 행동을 그대로 넣고 open loop와 1-step 방식으로 예측해본다.
- 결과: open loop이 1-step에 비해 훨씬 많은 오차가 누적되었다. 