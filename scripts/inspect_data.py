'''
<inspect_data.py overview>
모델을 만들기 전에 데이터부터 보는 코드를 만들기.
한마디로, 나중에 삽질하지 않기 위해 미리 데이터를 확인해보고 싶어서 만든 코드

확인하는 거:
1) shape, dtype이 예상대로 나오는지
2) s_{t+1}이 다음 스텝의 s_t와 정확히 같은지 (데이터가 깨진지 안깨진지 확인하기)
3) 차원마다 값의 범위가 얼마나 다른가? 
4) 한 스텝동안 상태가 얼마나 변하는지
'''

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg") # 창을 띄우지 않고 퍄일로만 저장하는 방법이라고 한다
import matplotlib.pyplot as plt
import numpy as np

# 참고: (reacher공식문서) https://gymnasium.farama.org/environments/mujoco/reacher/
# reacher-v5 관측 10차원의 의미
OBS_NAMES = [
    "cos(q1)", "cos(q2)", # 관절 1,2, 각도의 cos
    "sin(q1)","sin(q2)", # 관절 1,2, 각도의 sin
    "target_x", "target_y", # 목표 점 위치 (에피소드 동안 고정)
    "qvel1", "qvel2", # 관절 1,2, 각속도
    "tip-target_x", "tip-target_y" # 손끝 위치 - 목표 위치
]


def print_stats(title, x):
    """x: (샘플 수, 10) 배열의 차원별 통계를 표로 출력"""
    print(f"\n=== {title} ===")
    print(f"{'dim':>14} | {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
    print("-" * 52)
    for i, name in enumerate(OBS_NAMES):
        col = x[:, i]
        print(f"{name:>14} | {col.mean():8.3f} {col.std():8.3f} {col.min():8.3f} {col.max():8.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="data/train.npz")
    parser.add_argument("--fig", type=str, default="runs/day1_obs_hist.png")
    args = parser.parse_args()

    data = np.load(args.path)
    obs, actions, next_obs = data["obs"], data["actions"], data["next_obs"]
    assert len(OBS_NAMES) == obs.shape[-1], f"이름 {len(OBS_NAMES)}개, 차원 {obs.shape[-1]}개"
    # 1) 모양과 자료형
    print("=== shape / dtype ===")
    for key in data.files:
        print(f"{key:>9}: {data[key].shape} {data[key].dtype}")
    n_ep, T, obs_dim = obs.shape
    print(f"총 전이 수: {n_ep} 에피소드 x {T} 스텝 = {n_ep * T}")

    # 2) 데이터 무결성: t 스텝의 next_obs == t+1 스텝의 obs 이어야 한다
    max_gap = np.abs(next_obs[:, :-1] - obs[:, 1:]).max()
    print(f"\n[무결성] next_obs[t]와 obs[t+1]의 최대 차이: {max_gap:.2e} (0이면 정상)")

    # 목표 위치는 에피소드 동안 변하지 않아야 한다
    target_change = np.abs(obs[:, :, 4:6] - obs[:, :1, 4:6]).max()
    print(f"[무결성] 에피소드 내 목표 위치 최대 변화: {target_change:.2e} (0이면 정상)")

    # 3) 차원별 범위
    flat_obs = obs.reshape(-1, obs_dim)  # (N, 50, 10) -> (N*50, 10)
    print_stats("관측 s_t 통계", flat_obs)

    # 4) 한 스텝 변화량 delta = s_{t+1} - s_t
    flat_delta = (next_obs - obs).reshape(-1, obs_dim)
    print_stats("변화량 (s_{t+1} - s_t) 통계", flat_delta)

    print(f"\n행동 a_t: mean {actions.mean():.3f}, std {actions.std():.3f}, "
          f"min {actions.min():.3f}, max {actions.max():.3f}")

    # 히스토그램 저장
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for i, ax in enumerate(axes.flat):
        ax.hist(flat_obs[:, i], bins=50)
        ax.set_title(OBS_NAMES[i])
    fig.suptitle(f"Reacher-v5 observation distribution ({args.path})")
    fig.tight_layout()

    fig_path = Path(args.fig)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=100)
    print(f"\n히스토그램 저장: {fig_path}")


if __name__ == "__main__":
    main()