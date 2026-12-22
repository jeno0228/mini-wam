'''
기본 세팅 확인하기
'''

import torch
import gymnasium as gym

def check_torch():
    print("=== PyTorch ===")
    print("torch version     :", torch.__version__)
    print("CUDA available    :", torch.cuda.is_available())

    if torch.cuda.is_available():
            print("GPU 이름       :", torch.cuda.get_device_name(0))
            print("torch의 CUDA   :", torch.version.cuda)
    else:
        print("[경고] GPU를 못 찾음. CPU 전용 torch가 깔렸는지 확인할 것.")

def check_reacher():
    print("\n=== Reacher-v5 ===")
    env = gym.make("Reacher-v5")

    # 관측 공간 / 행동 공간: "모델에 무엇이 들어가고 무엇이 나오는가"를 정의한다.
    print("관측 공간 :", env.observation_space)
    print("행동 공간 :", env.action_space)

    obs, info = env.reset(seed=0)  # seed를 고정하면 매번 같은 초기 상태가 나온다
    print("초기 관측 shape :", obs.shape)

    total_reward = 0.0
    steps = 0
    while True:
        action = env.action_space.sample()  # 랜덤 행동
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

        # terminated: 과제 자체가 끝남 (Reacher에선 거의 안 일어남)
        # truncated : 시간 제한(50스텝)에 걸려서 잘림
        if terminated or truncated:
            break

    print(f"에피소드 길이 : {steps} 스텝")
    print(f"보상 합계     : {total_reward:.3f}")
    env.close()


if __name__ == "__main__":
    check_torch()
    check_reacher()