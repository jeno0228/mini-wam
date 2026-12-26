'''
MLP world model 학습 시키기

입력: s_t (10) + a_t (2) = 12 차원
출력: s_{t+1} - s_t (변화량, 10차원)
예측: s_{t+1} = s_t + 모델이 예측한 변화량
'''

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


OBS_NAMES = [
    "cos(q1)", "cos(q2)", # 관절 1,2, 각도의 cos
    "sin(q1)","sin(q2)", # 관절 1,2, 각도의 sin
    "target_x", "target_y", # 목표 점 위치 (에피소드 동안 고정)
    "qvel1", "qvel2", # 관절 1,2, 각속도
    "tip-target_x", "tip-target_y" # 손끝 위치 - 목표 위치
]



def load_transitions(path):
    '''
    npz 불러서 obs, actions, next_obs를 (N*50, dim)으로 펼치고,
    입력 x 와 정답 y를 만든다.
    '''
    data = np.load(path)
    obs = data["obs"].reshape(-1,10) # (N*50, 10)
    actions = data["actions"].reshape(-1,2) # (N*50, 2)
    next_obs = data["next_obs"].reshape(-1,10) # (N*50, 10)
    # x = obs + actions 붙이기 (12차원), y = next_obs - obs (변화량)
    x = np.concatenate([obs,actions], axis=1) # (N*50, 12) 모델의 입력
    y = next_obs - obs # (N*50,10) # 정답 = 변화량 (한 스텝 사이에서는 상태가 조금만 바뀌기에 변화량은 작고 다루기 쉬움)

    return x, y, obs, next_obs


class Normalizer:
    """차원별로 (값 - 평균) / 표준편차. 통계는 train 데이터로만 계산한다"""
    def __init__(self, data, eps=1e-6):
        # 차원별 mean, std 계산 (std는 eps로 바닥 깔기!)                 -> 예시 3
        self.mean = data.mean(axis=0)
        # 표준편차가 0인 차원이 있으면 0으로 나누게 한다.
        # 아주 작은 값으로 바닥(eps)을 깔아서 막는다.
        self.std = np.maximum(data.std(axis=0),eps)

    def normalize(self, x):
        return (x-self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean


#----------------------------------------------------
# World Model
#----------------------------------------------------

class WorldModel(nn.Module):
    """(정규화된 s,a) -> (정규화된 변화량)을 예측하는 MLP"""

    def __init__(self, in_dim=12, out_dim=10, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

#----------------------------------------------------
# evaluation
#----------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = loss_fn(model(xb),yb)
        total += loss.item() * len(xb) # 배치 평균 x 배치 크기 = 배치 합
        count += len(xb)
    return total / count


@torch.no_grad()
def per_dim_error(model, x, obs, next_obs, x_norm, y_norm, device):
    """실제 단위(정규화 전)로 s_{t+1} 예측 오차를 차원별로 계산하고 baseline과 비교한다"""
    model.eval()
    xt = torch.from_numpy(x_norm.normalize(x)).float().to(device)
    pred_delta = y_norm.denormalize(model(xt).cpu().numpy())
    pred_next = obs + pred_delta

    model_mse = ((pred_next - next_obs) ** 2).mean(axis=0)
    base_mse = ((obs - next_obs) ** 2).mean(axis=0)
    return model_mse, base_mse

#----------------------------------------------------
# 4. 메인
#----------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default="data/train.npz")
    parser.add_argument("--test", type=str, default="data/test.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="runs/world_model.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    # --- 데이터 ---
    x_train, y_train, _, _ = load_transitions(args.train)
    x_test, y_test, obs_test, next_obs_test = load_transitions(args.test)
    print(f"train {x_train.shape} -> {y_train.shape}, test {x_test.shape}")

    # 정규화 통계는 train으로만 해야함(test로 계산하면 test의 정보가 새어 들어갈수 있음)
    x_norm = Normalizer(x_train)
    y_norm = Normalizer(y_train)

    def to_tensor(a):
        return torch.from_numpy(a).float()

    train_ds = TensorDataset(to_tensor(x_norm.normalize(x_train)), to_tensor(y_norm.normalize(y_train)))
    test_ds = TensorDataset(to_tensor(x_norm.normalize(x_test)), to_tensor(y_norm.normalize(y_test)))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    
    # --- model, loss, optimizer ---
    model = WorldModel(hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 수: {n_params:,}")
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- 학습 루프 ---
    history = {"train": [], "test": []}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train() # 학습 모드
        total, count = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item() * len(xb)
            count += len(xb)

        train_loss = total / count
        test_loss = evaluate(model, test_loader, loss_fn, device)
        history["train"].append(train_loss)
        history["test"].append(test_loss)
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:3d} | train {train_loss:.5f} | test {test_loss:.5f} | {time.time() - start:.1f}s")

    ## --- 실제 단위로 평가: baseline(s_{t+1} = s_t}) 과 비교하기 ---
    model_mse, base_mse = per_dim_error(model, x_test, obs_test, next_obs_test, x_norm, y_norm, device)
    print("\n=== test 차원별 MSE (실제 단위) ===")
    print(f"{'dim':>14} | {'model':>10} {'baseline':>10} {'개선(배)':>9}")
    print("-" * 50)
    for i, name in enumerate(OBS_NAMES):
        ratio = base_mse[i] / model_mse[i] if model_mse[i] > 0 else float("inf")
        print(f"{name:>14} | {model_mse[i]:10.2e} {base_mse[i]:10.2e} {ratio:9.1f}")
    print(f"{'전체 평균':>14} | {model_mse.mean():10.2e} {base_mse.mean():10.2e} {base_mse.mean() / model_mse.mean():9.1f}")


    # --- 저장: model weights + 정규화 통계 + 설정 ---
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok = True)
    torch.save(
    {
        "model_state": model.state_dict(),
        "x_mean": x_norm.mean, "x_std": x_norm.std,
        "y_mean": y_norm.mean, "y_std": y_norm.std,
        "config": vars(args),
    },
    out_path,
    )
    print(f"\n모델 저장: {out_path}")

    # --- 학습 곡선 ---
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train"], label="train")
    ax.plot(history["test"], label="test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (normalized delta)")
    ax.set_yscale("log") 
    ax.legend()
    ax.set_title("World model training")
    fig.tight_layout()
    fig_path = out_path.parent / "world_model_loss.png"
    fig.savefig(fig_path, dpi=100)
    print(f"학습 곡선 저장: {fig_path}")


if __name__ == "__main__":
    main()