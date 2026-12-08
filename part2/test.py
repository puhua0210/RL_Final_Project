#!/usr/bin/env python3
"""
test.py
-------
CSE727 HW2 Part 2 - Task E (Obstacle Avoidance) 確定性評測腳本。

助教指定指令格式:
    python test.py --model <path> --episodes 100 --seed 42

功能:
1. 載入 Dueling Double DQN 模型，以確定性貪婪策略 (deterministic=True) 執行評測。
2. 所有可控亂數 (目標位置與目標偏航角抽樣、NumPy、PyTorch) 皆由 --seed 決定。
3. 每回合列印結果，結束後列印成功率 (Success rate) 與平均回合獎勵 (Mean episode reward)，
   並可選擇輸出逐回合 CSV。
4. 加上 --verbose 可每 50 步列印一次飛行狀態，方便搭配 Gazebo 畫面觀察。
"""

import argparse
from collections import Counter
import csv
import math
import os
import random

import numpy as np
import torch as th

from d3qn import LOAD_CUSTOM_OBJECTS, DuelingDoubleDQN
from drone_env import DroneObstacleEnv


def parse_args():
    parser = argparse.ArgumentParser(description='Task E D3QN evaluation')
    parser.add_argument('--model', type=str, required=True, help='模型 .zip 路徑')
    parser.add_argument('--episodes', type=int, default=100, help='評測回合數，預設 100')
    parser.add_argument('--seed', type=int, default=42, help='隨機種子，預設 42')
    parser.add_argument('--max-steps', type=int, default=600,
                        help='每回合步數上限，Task E 規定 600')
    parser.add_argument('--output', type=str, default=None, help='逐回合結果 CSV 輸出路徑 (可選)')
    parser.add_argument('--verbose', action='store_true', help='每 50 步列印飛行狀態')
    parser.add_argument('--show-target', action='store_true',
                        help='於 Gazebo 顯示綠色目標標記 (適合有畫面觀看)')
    parser.add_argument('--no-obstacles', action='store_true',
                        help='Stage 1 無障礙評測用: 停用寫死障礙物距離與碰撞判定')
    return parser.parse_args()


def compute_summary_stats(results: list[dict]) -> dict:
    """彙整評測回合統計指標。"""
    n = len(results)
    n_success = sum(int(r['success']) for r in results)
    n_collision = sum(int(r['collision']) for r in results)
    mean_reward = float(np.mean([float(r['episode_reward']) for r in results]))
    mean_final_dist = float(np.mean([float(r['final_dist_m']) for r in results]))
    mean_final_yaw = float(np.mean([float(r['final_yaw_err_deg']) for r in results]))
    reasons = Counter(str(r.get('termination_reason', '')) for r in results)
    return {
        'n': n,
        'n_success': n_success,
        'n_collision': n_collision,
        'success_pct': 100.0 * n_success / n,
        'collision_pct': 100.0 * n_collision / n,
        'mean_reward': mean_reward,
        'mean_final_dist': mean_final_dist,
        'mean_final_yaw': mean_final_yaw,
        'reasons': reasons,
    }


def save_test_summary(
    results: list[dict],
    csv_path: str,
    model_path: str | None = None,
    seed: int | None = None,
) -> None:
    """將評測總結儲存為 _summary.txt。"""
    if not results:
        return

    stats = compute_summary_stats(results)
    stem, _ = os.path.splitext(os.path.abspath(csv_path))
    summary_path = f'{stem}_summary.txt'
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    reason_str = ', '.join(f'{k}={v}' for k, v in sorted(stats['reasons'].items()))
    lines = [
        'Task E Evaluation Summary',
        '=' * 40,
    ]
    if model_path:
        lines.append(f'Model: {model_path}')
    if seed is not None:
        lines.append(f'Seed: {seed}')
    lines.extend([
        f'Source CSV: {csv_path}',
        f'Success rate: {stats["n_success"]}/{stats["n"]} ({stats["success_pct"]:.1f}%)',
        f'Mean episode reward: {stats["mean_reward"]:.2f}',
        f'Collision rate: {stats["n_collision"]}/{stats["n"]} ({stats["collision_pct"]:.1f}%)',
        f'Mean final distance to target: {stats["mean_final_dist"]:.3f} m',
        f'Mean final yaw error: {stats["mean_final_yaw"]:.1f} deg',
        f'Termination reasons: {reason_str}',
    ])
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Saved evaluation summary to: {summary_path}')


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f'Model file not found: {args.model}')

    # 固定所有可控亂數來源
    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)

    env = DroneObstacleEnv(
        max_steps=args.max_steps,
        show_target=args.show_target,
        use_obstacles=not args.no_obstacles,
    )
    model = DuelingDoubleDQN.load(
        args.model, device='cpu', custom_objects=LOAD_CUSTOM_OBJECTS
    )

    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(
            f'Observation shape mismatch: model={model.observation_space.shape}, '
            f'env={env.observation_space.shape}'
        )

    print(
        f'\n[Task E Evaluation] model={args.model} | episodes={args.episodes} | '
        f'seed={args.seed} | max_steps={args.max_steps}',
        flush=True,
    )

    results = []
    try:
        for ep in range(1, args.episodes + 1):
            # 僅於第一回合傳入 seed，之後沿用同一個亂數序列，確保整體可重現
            obs, reset_info = env.reset(seed=args.seed if ep == 1 else None)
            target = reset_info['target']
            ep_reward = 0.0
            info = {}

            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                ep_reward += reward

                if args.verbose and info['step_count'] % 50 == 0:
                    print(
                        f'    step={info["step_count"]:3d} | act={int(action)} | '
                        f'dist={info["dist_to_goal"]:5.2f}m | '
                        f'yaw_err={info["yaw_err_deg"]:5.1f}deg | '
                        f'clear={info["nearest_obs_clear"]:5.2f}m',
                        flush=True,
                    )

                if terminated or truncated:
                    break

            success = bool(info.get('is_success', False))
            results.append({
                'episode': ep,
                'target_x': round(float(target[0]), 3),
                'target_y': round(float(target[1]), 3),
                'target_z': round(float(target[2]), 3),
                'target_yaw_deg': round(float(reset_info['target_yaw_deg']), 1),
                'success': int(success),
                'episode_reward': round(ep_reward, 3),
                'episode_length': int(info.get('step_count', 0)),
                'collision': int(bool(info.get('collision', False))),
                'termination_reason': info.get('termination_reason', ''),
                'final_dist_m': round(float(info.get('dist_to_goal', math.nan)), 3),
                'final_yaw_err_deg': round(float(info.get('yaw_err_deg', math.nan)), 1),
            })

            r = results[-1]
            print(
                f'[Eval] ep={ep:3d} | target=({r["target_x"]:5.2f}, {r["target_y"]:5.2f}, '
                f'{r["target_z"]:4.2f}, {r["target_yaw_deg"]:6.1f}deg) | '
                f'{"SUCCESS" if success else "fail   "} | R={r["episode_reward"]:8.2f} | '
                f'len={r["episode_length"]:3d} | reason={r["termination_reason"]:<16} | '
                f'dist={r["final_dist_m"]:5.2f}m | yaw_err={r["final_yaw_err_deg"]:5.1f}deg',
                flush=True,
            )
    except KeyboardInterrupt:
        print('\n[Eval] Interrupted by user, summarizing completed episodes.', flush=True)
    finally:
        env.close()

    if not results:
        print('[Eval] No completed episodes.')
        return

    stats = compute_summary_stats(results)

    print('-' * 100)
    print(f'Success rate: {stats["n_success"]}/{stats["n"]} ({stats["success_pct"]:.1f}%)')
    print(f'Mean episode reward: {stats["mean_reward"]:.2f}')
    print(f'Collision rate: {stats["n_collision"]}/{stats["n"]} ({stats["collision_pct"]:.1f}%)')
    print(f'Mean final distance to target: {stats["mean_final_dist"]:.3f} m')

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f'Saved per-episode results to: {args.output}')
        save_test_summary(
            results,
            args.output,
            model_path=args.model,
            seed=args.seed,
        )


if __name__ == '__main__':
    main()
