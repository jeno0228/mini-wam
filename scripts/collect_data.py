'''
<collect_data.py overview>

world model에게 '교과서'를 만드는 스크립트

"팔이 지금 이 상태일 때, 다음 순간 팔은 어떤 상태가 될까"를 모델이 배우려면,
정답이 달린 데이터가 많이 필요.

collect_data.py에서는
1. Reacher 팔에 랜덤 행동을 줘본다.
2. 그때마다 "힘주기 전, 준 힘, 힘 준 상태"를 기록
3. 이걸 5만 번 반복해서 파일로 저장

<defining variables>

1. 한 스텝
obs: observation(지금 팔의 상태) / 숫자 10개 관절 각도
action: 지금 팔에 준 힘. / 숫자 2개
next_obs: 힘을 준 직후 팔의 상태 / 숫자 10개

이 세개를 묶은 한 쌍이 문제 하나와 정답

2. 에피소드 하나짜리(50개 짜리 스텝)
ep_obs: 한 에피소드 동안의 obs (obs 50개)
ep_action: 한 에피소드 동안의 action (action 50개)
ep_next_obs: 한 에피소드 동안의 next_obs (next_obs 50개)

3. 전체짜리 (에피소드 1000개 짜리 모음)
all_obs: ep_obs를 1000개를 모은 리스트
all_actions: ep_actions 1000개
all_next_obs: ep_next_obs 1000개
'''

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

def collect(num_episodes: int, seed: int):
    env = gym.make("Reacher-v5")
    env.action_space.seed(seed)
    
    obs, _ = env.reset(seed=seed)
    all_obs, all_actions, all_next_obs = [], [], []
    for ep in range(num_episodes):
        # 두 번째 에피소드부터는 seed 없이 reset
        if ep > 0:
            obs, _ = env.reset()    
        ep_obs, ep_actions, ep_next_obs = [], [], []
        while True:
            # 랜덤 행동 -> step -> append 3개 -> obs 갱신
            action = env.action_space.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)

            ep_obs.append(obs)
            ep_actions.append(action)
            ep_next_obs.append(next_obs)

            obs = next_obs
            if terminated or truncated:
                break

        # 에피소드 리스트 3개를 전체 리스트에 append
        all_obs.append(ep_obs)
        all_actions.append(ep_actions)
        all_next_obs.append(ep_next_obs)
    env.close()

    # 모든 에피소드 길이가 같아야 (N, T, dim) 배열로 만들 수 있다. Reacher는 항상 50스텝.
    lengths = {len(e) for e in all_obs}
    assert len(lengths) == 1, f"에피소드 길이가 제각각임: {lengths}"

    # float64 -> float32: PyTorch 모델은 보통 float32로 계산한다.
    # 미리 바꿔두면 용량도 절반이 되고, 나중에 dtype 불일치 에러도 안 난다.
    return (
        np.array(all_obs, dtype=np.float32),
        np.array(all_actions, dtype=np.float32),
        np.array(all_next_obs, dtype=np.float32),
    )



def main():
    parser = argparse.ArgumentParser(description="Reacher-v5 랜덤 전이 데이터 수집")
    parser.add_argument("--episodes", type=int, default=1000, help="수집할 에피소드 수")
    parser.add_argument("--seed", type=int, default=0, help="랜덤 시드 (train/test는 다르게 할것!)")
    parser.add_argument("--out", type=str, default="data/train.npz", help="저장 경로")
    args = parser.parse_args()

    print(f"수집 시작: episodes={args.episodes}, seed={args.seed}")
    obs, actions, next_obs = collect(args.episodes, args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)  # data/ 폴더가 없으면 만든다
    np.savez_compressed(out_path, obs=obs, actions=actions, next_obs=next_obs)

    print(f"저장 완료: {out_path}")
    print(f"  obs {obs.shape}, actions {actions.shape}, next_obs {next_obs.shape}")



if __name__ == "__main__":
    main()