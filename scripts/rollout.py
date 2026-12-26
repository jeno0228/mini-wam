'''
World Model로 여러 스텝 상상하기(rollout) + 오차가 쌓이는지 확인하는 코드

같은 test 에피소드에서, 실제로 했던 행동 a_0 ... a_49를 그대로 두고 두가지 방식으로 에측
- open-loop(상상만): 첫 상태 s_0만 실제 값을 주고, 그 다음부터는 모델이 예측한 상태를 다시 입력으로 넣는다.
- 1-step(closed loop 원리와 비슷): 매 스텝마다 실제 상태 s_t를 넣고 다음 한 스텝만 예측
'''

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_world_model import WorldModel

def load_model(path, device):
    '''체크포인트에서 모델과 정규화 통계를 꺼냄
    {
            "model_state": model.state_dict(),
            "x_mean": x_norm.mean, "x_std": x_norm.std,
            "y_mean": y_norm.mean, "y_std": y_norm.std,
            "config": vars(args),
        },
        out_path,
        )
    '''
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = WorldModel(hidden=ckpt["config"]["hidden"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_next(model, ckpt, s, a, device):
    x = np.concatenate([s,a], axis=1) # 상태와 행동을 옆으로 붙임 (B,12)
    x_n = (x - ckpt["x_mean"]) / ckpt["x_std"] # 정규화
    d_n = model(torch.from_numpy(x_n).float().to(device)).cpu().numpy() # 정규화 된 변화량 예측 (B,10)
    delta = d_n * ckpt["y_std"] + ckpt["y_mean"] # denormalizing
    return s + delta

def rollout(model, ckpt, obs, actions, next_obs, device):
    '''
    obs, actions, next_obs: (E,T,dim) = (에피소드 수, 스텝 수, 차원)
    반환: real, open_loop, one_step 모두 (E,T,10). index k = k+1 스텝 뒤 상태
    '''

    E, T, _ = obs.shape
    real = next_obs
    open_loop = np.zeros_like(next_obs)
    one_step = np.zeros_like(next_obs)

    s_hat = obs[:,0] # 실제 s_0에서 시작한다
    for t in range(T): # 50스텝 동안 반복
        s_hat = predict_next(model, ckpt, s_hat, actions[:, t], device) # 내 예측에서 한 스텝 더 상상하고, s_hat을 덮어쓴다
        open_loop[:,t] = s_hat # 상상 한 결과를 기록
        one_step[:,t] = predict_next(model, ckpt, obs[:, t], actions[:, t], device) # 실체 상태에서 한 스텝 예측한 것도 기록
    return real, open_loop, one_step


def norm_mse(pred, real, std):
    '''차원마다 train 표준편차로 나눠서 단위를 맞춘 뒤 MSE. (E, T, 10) -> (T,)'''
    return (((pred -real) / std) ** 2).mean(axis=(0,2))

def tip_pos(s):
    '''손끝 위치 = (손끝 - 목표) + 목표'''
    return s[...,8:10] + s[...,4:6]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="runs/world_model.pt")
    parser.add_argument("--test", type=str, default="data/test.npz")
    parser.add_argument("--episode", type=int, default=0, help="궤적 그림에 쓸 에피소드 번호")
    parser.add_argument("--out", type=str, default="runs/world_model_rollout.png")
    args = parser.parse_args()


    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.model, device)

    data = np.load(args.test)
    obs, actions, next_obs = data["obs"], data["actions"], data["next_obs"] # (100, 50, dim)
    print(f"test 에피소드 {obs.shape[0]}개, 각 {obs.shape[1]} 스텝")

    real, open_loop, one_step = rollout(model, ckpt, obs, actions, next_obs, device)

    # -- 오차 계산 ---
    std = ckpt["x_std"][:10]
    err_open = norm_mse(open_loop, real, std) # (50,) 스텝마다 오차가 하나씩 들어있음
    err_one = norm_mse(one_step, real, std) # (50,) 스텝마다 오차가 하나씩 들어있음
    tip_open = np.linalg.norm(tip_pos(open_loop) - tip_pos(real), axis=-1).mean(axis=0) # (T,) 미터
    tip_one = np.linalg.norm(tip_pos(one_step) - tip_pos(real), axis=-1).mean(axis=0)

    print("\n=== 스텝별 오차 (정규화 MSE / 손끝 위치 오차) ===")
    print(f"{'step':>5} | {'open-loop':>10} {'1-step':>10} {'배':>8} | {'손끝 open':>10} {'손끝 1-step':>11}")
    print("-" * 68)
    for k in [1,2,5,10,20,30,50]:
        i = k-1
        print(f"{k:5d} | {err_open[i]:10.2e} {err_one[i]:10.2e} {err_open[i] / err_one[i]:8.1f} |"
                      f" {tip_open[i] * 100:8.2f}cm {tip_one[i] * 100:9.2f}cm")
    print(f"\nopen-loop 오차: 1스텝 {err_open[0]:.2e} -> 50스텝 {err_open[-1]:.2e} ({err_open[-1] / err_open[0]:.0f}배)")


    # --- 그림: (왼쪽) 스텝별 오차, (오른쪽) 한 에피소드의 손끝 궤적 ---
    steps = np.arange(1, len(err_open) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(steps, err_open, label="open-loop (imagination only)")
    ax.plot(steps, err_one, label="1-step (real obs every step)")
    ax.set_yscale("log")
    ax.set_xlabel("steps ahead")
    ax.set_ylabel("normalized MSE")
    ax.set_title("Rollout error vs horizon")
    ax.legend()

    ax = axes[1]
    e = args.episode
    r, o = tip_pos(real[e]), tip_pos(open_loop[e])
    start = tip_pos(obs[e, 0])
    ax.plot(r[:, 0], r[:, 1], "-", label="real")
    ax.plot(o[:, 0], o[:, 1], "--", label="imagined (open-loop)")
    ax.scatter(*start, c="k", marker="o", label="start", zorder=3)
    ax.scatter(*obs[e, 0, 4:6], c="r", marker="x", label="target", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Fingertip path (test episode {e})")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"그림 저장: {out}")


if __name__ == "__main__":
    main()