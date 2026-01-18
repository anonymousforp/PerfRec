"""
PerfRec Experiment Code
=======================
Code for running experiments on VirtualTB and other environments.

Usage:
    python experiment.py --env VirtualTB --seed 42
    python experiment.py --env VirtualTB --mode ablation
    python experiment.py --env VirtualTB --mode hyperparameter
"""

import os
import json
import argparse
import numpy as np
import torch
from typing import Dict, Tuple
from datetime import datetime
from tqdm import tqdm
import gym
import virtualTB
from perfrec import PerfRecConfig, PerfRecTrainer, ReplayBuffer


# =============================================================================
# Environment Wrapper
# =============================================================================

class VirtualTBWrapper:
    """Wrapper for VirtualTB environment."""
    
    def __init__(self):
        try:
            import virtualTB
            self.env = gym.make('VirtualTB-v0')
        except ImportError:
            raise ImportError("Please install virtualTB: pip install virtualTB")
        
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.shape[0]
        
        print(f"VirtualTB Environment:")
        print(f"  State dim: {self.state_dim}")
        print(f"  Action dim: {self.action_dim}")
    
    def reset(self) -> np.ndarray:
        result = self.env.reset()
        return result[0] if isinstance(result, tuple) else result
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
        
        result = self.env.step(action)
        
        if len(result) == 5:
            next_state, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            next_state, reward, done, info = result
        
        return next_state, reward, done, info
    
    def close(self):
        self.env.close()


# =============================================================================
# Data Collection
# =============================================================================

def collect_offline_data(
    env: VirtualTBWrapper,
    num_episodes: int = 1000,
    max_steps: int = 100,
    exploration_noise: float = 0.3
) -> ReplayBuffer:
    """Collect offline data using random policy."""
    print(f"\nCollecting offline data: {num_episodes} episodes...")
    
    buffer = ReplayBuffer(
        capacity=num_episodes * max_steps,
        state_dim=env.state_dim,
        action_dim=env.action_dim
    )
    
    total_rewards = []
    
    for ep in tqdm(range(num_episodes), desc="Collecting"):
        state = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            action = np.random.randn(env.action_dim) * exploration_noise
            action = np.clip(action, -1.0, 1.0)
            
            next_state, reward, done, _ = env.step(action)
            buffer.add(state, action, reward, next_state, done)
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
    
    print(f"Collection complete. Buffer size: {len(buffer)}")
    print(f"Avg reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    
    return buffer


# =============================================================================
# Evaluation
# =============================================================================

def evaluate(
    trainer: PerfRecTrainer,
    env: VirtualTBWrapper,
    num_episodes: int = 100,
    max_steps: int = 100
) -> Dict[str, float]:
    """Evaluate the trained policy."""
    episode_rewards = []
    episode_lengths = []
    
    for _ in tqdm(range(num_episodes), desc="Evaluating", leave=False):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done and steps < max_steps:
            action = trainer.select_action(state, deterministic=False)
            next_state, reward, done, _ = env.step(action)
            
            total_reward += reward
            steps += 1
            state = next_state
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
    
    r_cumu = np.mean(episode_rewards)
    r_cumu_std = np.std(episode_rewards)
    lengths = np.mean(episode_lengths)
    r_avg = np.mean([r / l if l > 0 else 0 for r, l in zip(episode_rewards, episode_lengths)])
    r_avg_std = np.std([r / l if l > 0 else 0 for r, l in zip(episode_rewards, episode_lengths)])
    
    return {
        'R_cumu': r_cumu,
        'R_cumu_std': r_cumu_std,
        'R_avg': r_avg,
        'R_avg_std': r_avg_std,
        'Length': lengths
    }


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiment(args) -> Dict[str, float]:
    """Run the main experiment."""
    print("=" * 60)
    print("PerfRec Experiment")
    print("=" * 60)
    print(f"Environment: {args.env}")
    print(f"Seed: {args.seed}")
    print("=" * 60)
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create environment
    env = VirtualTBWrapper()
    
    # Configuration
    config = PerfRecConfig(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_flow_steps=args.flow_steps,
        num_value_samples=args.num_value_samples,
        gamma=args.gamma,
        tau=args.tau,
        advantage_threshold_percentile=args.advantage_threshold,
        distillation_coef=args.distill_coef,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        flow_iterations=args.flow_iterations,
        q_iterations=args.q_iterations,
        policy_iterations=args.policy_iterations,
        device=args.device
    )
    
    # Collect or load offline data
    if args.data_path and os.path.exists(args.data_path):
        print(f"Loading data from {args.data_path}")
        data = np.load(args.data_path)
        buffer = ReplayBuffer(
            capacity=len(data['states']),
            state_dim=env.state_dim,
            action_dim=env.action_dim
        )
        for i in range(len(data['states'])):
            buffer.add(
                data['states'][i],
                data['actions'][i],
                data['rewards'][i],
                data['next_states'][i],
                data['dones'][i]
            )
    else:
        buffer = collect_offline_data(
            env,
            num_episodes=args.collect_episodes,
            max_steps=args.max_episode_len,
            exploration_noise=args.exploration_noise
        )
        
        if args.save_data:
            os.makedirs(args.output_dir, exist_ok=True)
            data_path = os.path.join(args.output_dir, f"{args.env}_data.npz")
            np.savez(
                data_path,
                states=buffer.states[:len(buffer)].numpy(),
                actions=buffer.actions[:len(buffer)].numpy(),
                rewards=buffer.rewards[:len(buffer)].numpy(),
                next_states=buffer.next_states[:len(buffer)].numpy(),
                dones=buffer.dones[:len(buffer)].numpy()
            )
            print(f"Saved data to {data_path}")
    
    buffer.device = args.device
    
    # Create trainer
    trainer = PerfRecTrainer(config, buffer)
    
    # Train
    trainer.train()
    
    # Evaluate
    print("\nFinal Evaluation...")
    metrics = evaluate(trainer, env, num_episodes=args.eval_episodes, max_steps=args.max_episode_len)
    
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"R_cumu: {metrics['R_cumu']:.2f} ± {metrics['R_cumu_std']:.2f}")
    print(f"R_avg:  {metrics['R_avg']:.4f} ± {metrics['R_avg_std']:.4f}")
    print(f"Length: {metrics['Length']:.1f}")
    
    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    
    model_path = os.path.join(args.output_dir, f"perfrec_{args.env}_seed{args.seed}.pt")
    trainer.save(model_path)
    
    results = {
        'args': vars(args),
        'metrics': metrics,
        'history': {k: [float(v) for v in vals] for k, vals in trainer.history.items()}
    }
    results_path = os.path.join(args.output_dir, f"results_{args.env}_seed{args.seed}.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")
    
    env.close()
    return metrics


# =============================================================================
# Ablation Study
# =============================================================================

def run_ablation(args):
    """Run ablation study."""
    print("=" * 60)
    print("Ablation Study")
    print("=" * 60)
    
    results = {}
    
    # Full model
    print("\n[1/4] Full Model")
    args_full = argparse.Namespace(**vars(args))
    args_full.output_dir = os.path.join(args.output_dir, 'full')
    metrics = run_experiment(args_full)
    results['Full'] = metrics['R_avg']
    
    # Without Q-guidance (set distillation_coef very high)
    print("\n[2/4] Without Q-guidance")
    args_no_q = argparse.Namespace(**vars(args))
    args_no_q.distill_coef = 100.0  # Dominate with distillation
    args_no_q.output_dir = os.path.join(args.output_dir, 'no_q_guidance')
    metrics = run_experiment(args_no_q)
    results['w/o Q-guidance'] = metrics['R_avg']
    
    # Without distillation
    print("\n[3/4] Without Distillation")
    args_no_distill = argparse.Namespace(**vars(args))
    args_no_distill.distill_coef = 0.0
    args_no_distill.output_dir = os.path.join(args.output_dir, 'no_distillation')
    metrics = run_experiment(args_no_distill)
    results['w/o Distillation'] = metrics['R_avg']
    
    # Without advantage conditioning (always I=1)
    print("\n[4/4] Without Advantage Conditioning")
    args_no_adv = argparse.Namespace(**vars(args))
    args_no_adv.advantage_threshold = 0.0  # All actions get I=1
    args_no_adv.output_dir = os.path.join(args.output_dir, 'no_advantage_cond')
    metrics = run_experiment(args_no_adv)
    results['w/o Advantage Cond.'] = metrics['R_avg']
    
    # Summary
    print("\n" + "=" * 60)
    print("Ablation Results")
    print("=" * 60)
    full_result = results['Full']
    for name, r_avg in results.items():
        delta = ((r_avg - full_result) / abs(full_result) * 100) if name != 'Full' else 0
        print(f"  {name:25s}: R_avg = {r_avg:.4f} ({delta:+.2f}%)")
    
    # Save
    with open(os.path.join(args.output_dir, 'ablation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)


# =============================================================================
# Hyperparameter Study
# =============================================================================

def run_hyperparameter_study(args):
    """Run hyperparameter sensitivity analysis."""
    print("=" * 60)
    print("Hyperparameter Study")
    print("=" * 60)
    
    # Reduce iterations for faster study
    args.flow_iterations = args.flow_iterations // 2
    args.q_iterations = args.q_iterations // 2
    args.policy_iterations = args.policy_iterations // 2
    
    # Threshold study
    print("\n1. Advantage Threshold Percentile")
    thresholds = [10, 20, 30, 40, 50, 60, 70]
    threshold_results = []
    
    for threshold in thresholds:
        print(f"\n  Threshold: {threshold}%")
        study_args = argparse.Namespace(**vars(args))
        study_args.advantage_threshold = threshold
        study_args.output_dir = os.path.join(args.output_dir, f'threshold_{threshold}')
        
        metrics = run_experiment(study_args)
        threshold_results.append({
            'threshold': threshold,
            'R_avg': metrics['R_avg'],
            'R_avg_std': metrics['R_avg_std']
        })
    
    # Alpha study
    print("\n2. Distillation Coefficient")
    alphas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    alpha_results = []
    
    for alpha in alphas:
        print(f"\n  Alpha: {alpha}")
        study_args = argparse.Namespace(**vars(args))
        study_args.distill_coef = alpha
        study_args.output_dir = os.path.join(args.output_dir, f'alpha_{alpha}')
        
        metrics = run_experiment(study_args)
        alpha_results.append({
            'alpha': alpha,
            'R_avg': metrics['R_avg'],
            'R_avg_std': metrics['R_avg_std']
        })
    
    # Save
    hp_results = {
        'threshold_study': threshold_results,
        'alpha_study': alpha_results
    }
    with open(os.path.join(args.output_dir, 'hyperparameter_study.json'), 'w') as f:
        json.dump(hp_results, f, indent=2)
    
    # Summary
    print("\n" + "=" * 60)
    print("Hyperparameter Study Results")
    print("=" * 60)
    
    print("\nThreshold Percentile:")
    for r in threshold_results:
        print(f"  {r['threshold']:3d}%: R_avg = {r['R_avg']:.4f} ± {r['R_avg_std']:.4f}")
    
    print("\nDistillation Coefficient:")
    for r in alpha_results:
        print(f"  {r['alpha']:4.2f}: R_avg = {r['R_avg']:.4f} ± {r['R_avg_std']:.4f}")


# =============================================================================
# Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='PerfRec Experiments')
    
    # Environment
    parser.add_argument('--env', type=str, default='VirtualTB')
    
    # Data
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--collect_episodes', type=int, default=1000)
    parser.add_argument('--exploration_noise', type=float, default=0.3)
    parser.add_argument('--save_data', action='store_true')
    
    # Model
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--flow_steps', type=int, default=10)
    parser.add_argument('--num_value_samples', type=int, default=16)
    
    # Training
    parser.add_argument('--flow_iterations', type=int, default=50000)
    parser.add_argument('--q_iterations', type=int, default=50000)
    parser.add_argument('--policy_iterations', type=int, default=50000)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--distill_coef', type=float, default=1.0)
    parser.add_argument('--advantage_threshold', type=float, default=30.0)
    
    # Evaluation
    parser.add_argument('--eval_episodes', type=int, default=100)
    parser.add_argument('--max_episode_len', type=int, default=100)
    
    # Experiment
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    
    # Mode
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'ablation', 'hyperparameter'])
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.mode == 'train':
        run_experiment(args)
    elif args.mode == 'ablation':
        run_ablation(args)
    elif args.mode == 'hyperparameter':
        run_hyperparameter_study(args)


if __name__ == '__main__':
    main()