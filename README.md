# Mini WAM

world action model을 공부하기 위해 만든 레파지토리.

데스크탑 환경(gpu: 5070ti)에서도 돌아갈 수 있게 구현함.

## 무엇을 검증하나

| 단계 | 내용 | 상태 |
|---|---|---|
| 0 | 개발 환경 세팅 | 완료 |
| 1 | 랜덤 행동 데이터 수집 + 월드모델 `(s, a) → s'` 학습, 여러 스텝 상상 시 오차 누적 확인 | 진행 중 (데이터 수집 완료) |
| 2 | 월드모델로 행동 계획 (MPC), open-loop vs closed-loop 비교 | 예정 |
| 3 | 관측에서 속도를 빼고 causal transformer로 과거 전체를 보며 다음 상태와 행동을 동시에 예측 (autoregressive) | 예정 |

## 기술 스택

gymansium의 reacher-v5로 간단히 구현

| 구분 | 사용 |
|---|---|
| 언어 | Python 3.12 |
| 딥러닝 | PyTorch 2.16 (CUDA 13.2) |
| 시뮬레이션 | Gymnasium 1.4 + MuJoCo (`Reacher-v5`) |
| 데이터 / 시각화 | NumPy, Matplotlib |
| 실행 환경 | Windows 11, RTX 5070 Ti (16GB) |

## 프로젝트 구조

```
mini-wam/
├── scripts/
│   ├── check_env.py      # 개발 환경 확인 (GPU, Reacher-v5)
│   ├── collect_data.py   # 랜덤 행동으로 (s, a, s') 데이터 수집
│   └── inspect_data.py   # 데이터 통계, 무결성 검사, 히스토그램
├── docs/
│   └── develop.md        # 개발일지
├── data/                 # 수집한 데이터 (Git 제외)
├── runs/                 # 실험 결과, 그래프 (Git 제외)
└── requirements.txt
```

## 실행 방법

```powershell
# 1. 가상환경 만들기 (Python 3.12)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. 패키지 설치 (torch CUDA 빌드 때문에 PyTorch 주소를 추가로 지정)
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132

# 3. 환경 확인
python scripts/check_env.py

# 4. 데이터 수집 (train / test는 seed를 다르게)
python scripts/collect_data.py --episodes 1000 --seed 0 --out data/train.npz
python scripts/collect_data.py --episodes 100  --seed 1 --out data/test.npz

# 5. 데이터 확인 (runs/day1_obs_hist.png 생성)
python scripts/inspect_data.py --path data/train.npz
```
