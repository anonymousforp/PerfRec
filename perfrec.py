"""
PerfRec: Preference-aware Flow for Recommendation
=================================================
A flow-based offline RL framework for sequential recommendation.

Components:
1. Flow-matching BC policy (Stage 1)
2. Twin Q-networks (Stage 2)
3. Advantage-conditioned one-step policy (Stage 3)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from copy import deepcopy


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PerfRecConfig:
    """Configuration for PerfRec model."""
    # Dimensions (will be set based on environment)
    state_dim: int = 88
    action_dim: int = 29
    hidden_dim: int = 256
    num_layers: int = 3
    
    # Flow matching
    num_flow_steps: int = 10
    
    # Value learning
    num_value_samples: int = 16
    gamma: float = 0.99
    tau: float = 0.005
    
    # Advantage conditioning
    advantage_threshold_percentile: float = 30.0
    indicator_embed_dim: int = 64
    
    # Training
    distillation_coef: float = 1.0
    learning_rate: float = 3e-4
    batch_size: int = 256
    
    # Training iterations for each stage
    flow_iterations: int = 50000
    q_iterations: int = 50000
    policy_iterations: int = 50000
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# MLP Utility
# =============================================================================

class MLP(nn.Module):
    """Multi-layer perceptron with ReLU activation."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout: float = 0.0
    ):
        super().__init__()
        
        layers = []
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# Flow-Matching BC Policy
# =============================================================================

class FlowBCPolicy(nn.Module):
    """Flow-matching behavior cloning policy.
    
    Learns a velocity field v(t, s, x) that transforms noise to actions.
    """
    
    def __init__(self, config: PerfRecConfig):
        super().__init__()
        self.config = config
        
        # Velocity field network
        # Input: state (state_dim) + x (action_dim) + t (1)
        input_dim = config.state_dim + config.action_dim + 1
        self.velocity_net = MLP(
            input_dim=input_dim,
            hidden_dim=config.hidden_dim,
            output_dim=config.action_dim,
            num_layers=config.num_layers
        )
    
    def get_velocity(
        self,
        t: torch.Tensor,
        state: torch.Tensor,
        x: torch.Tensor
    ) -> torch.Tensor:
        """Compute velocity field v(t, s, x).
        
        Args:
            t: (batch_size, 1) or (batch_size,) - time in [0, 1]
            state: (batch_size, state_dim)
            x: (batch_size, action_dim) - current position
        
        Returns:
            velocity: (batch_size, action_dim)
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        
        inputs = torch.cat([state, x, t], dim=-1)
        velocity = self.velocity_net(inputs)
        
        return velocity
    
    def compute_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> torch.Tensor:
        """Compute flow matching loss.
        
        Args:
            state: (batch_size, state_dim)
            action: (batch_size, action_dim) - target action
        
        Returns:
            loss: scalar
        """
        batch_size = state.shape[0]
        device = state.device
        
        # Sample noise and time
        z = torch.randn(batch_size, self.config.action_dim, device=device)
        t = torch.rand(batch_size, 1, device=device)
        
        # Linear interpolation: x_t = (1-t) * z + t * action
        x_t = (1 - t) * z + t * action
        
        # Target velocity: action - z
        target_velocity = action - z
        
        # Predicted velocity
        pred_velocity = self.get_velocity(t, state, x_t)
        
        # MSE loss
        loss = F.mse_loss(pred_velocity, target_velocity)
        
        return loss
    
    def sample(
        self,
        state: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None
    ) -> torch.Tensor:
        """Generate actions via Euler integration.
        
        Args:
            state: (batch_size, state_dim)
            z: (batch_size, action_dim) - initial noise (optional)
            num_steps: number of Euler steps
        
        Returns:
            action: (batch_size, action_dim)
        """
        batch_size = state.shape[0]
        device = state.device
        num_steps = num_steps or self.config.num_flow_steps
        
        if z is None:
            z = torch.randn(batch_size, self.config.action_dim, device=device)
        
        # Euler integration
        x = z
        dt = 1.0 / num_steps
        
        for step in range(num_steps):
            t = torch.full((batch_size, 1), step * dt, device=device)
            velocity = self.get_velocity(t, state, x)
            x = x + dt * velocity
        
        return x


# =============================================================================
# Twin Q-Networks
# =============================================================================

class QNetwork(nn.Module):
    """Q-network for state-action value estimation."""
    
    def __init__(self, config: PerfRecConfig):
        super().__init__()
        
        input_dim = config.state_dim + config.action_dim
        self.q_net = MLP(
            input_dim=input_dim,
            hidden_dim=config.hidden_dim,
            output_dim=1,
            num_layers=config.num_layers
        )
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Compute Q-value."""
        inputs = torch.cat([state, action], dim=-1)
        q_value = self.q_net(inputs)
        return q_value


class TwinQNetwork(nn.Module):
    """Twin Q-networks for reducing overestimation bias."""
    
    def __init__(self, config: PerfRecConfig):
        super().__init__()
        self.q1 = QNetwork(config)
        self.q2 = QNetwork(config)
    
    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Q-values from both networks."""
        q1 = self.q1(state, action)
        q2 = self.q2(state, action)
        return q1, q2
    
    def q_min(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Compute minimum Q-value."""
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


# =============================================================================
# Advantage-Conditioned One-Step Policy
# =============================================================================

class OneStepPolicy(nn.Module):
    """Advantage-conditioned one-step policy.
    
    Generates actions in a single forward pass, conditioned on I ∈ {0, 1}.
    """
    
    def __init__(self, config: PerfRecConfig):
        super().__init__()
        self.config = config
        
        # Advantage indicator embedding
        self.indicator_embedding = nn.Embedding(2, config.indicator_embed_dim)
        
        # Policy network
        input_dim = config.state_dim + config.action_dim + config.indicator_embed_dim
        self.policy_net = MLP(
            input_dim=input_dim,
            hidden_dim=config.hidden_dim,
            output_dim=config.action_dim,
            num_layers=config.num_layers
        )
    
    def forward(
        self,
        state: torch.Tensor,
        z: torch.Tensor,
        indicator: torch.Tensor
    ) -> torch.Tensor:
        """Generate action conditioned on state, noise, and advantage indicator.
        
        Args:
            state: (batch_size, state_dim)
            z: (batch_size, action_dim) - noise vector
            indicator: (batch_size,) - advantage indicator (0 or 1)
        
        Returns:
            action: (batch_size, action_dim)
        """
        ind_emb = self.indicator_embedding(indicator.long())
        inputs = torch.cat([state, z, ind_emb], dim=-1)
        action = self.policy_net(inputs)
        
        return action
    
    def sample(
        self,
        state: torch.Tensor,
        indicator: int = 1,
        z: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Sample action with given indicator."""
        batch_size = state.shape[0]
        device = state.device
        
        if z is None:
            z = torch.randn(batch_size, self.config.action_dim, device=device)
        
        ind = torch.full((batch_size,), indicator, device=device, dtype=torch.long)
        
        return self.forward(state, z, ind)


# =============================================================================
# Replay Buffer
# =============================================================================

class ReplayBuffer:
    """Replay buffer for storing transitions."""
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int, device: str = "cpu"):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        
        self.states = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.actions = torch.zeros((capacity, action_dim), dtype=torch.float32)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.dones = torch.zeros((capacity,), dtype=torch.float32)
    
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Add a transition to the buffer."""
        self.states[self.ptr] = torch.from_numpy(state).float()
        self.actions[self.ptr] = torch.from_numpy(action).float()
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = torch.from_numpy(next_state).float()
        self.dones[self.ptr] = float(done)
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions."""
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return {
            'state': self.states[indices].to(self.device),
            'action': self.actions[indices].to(self.device),
            'reward': self.rewards[indices].to(self.device),
            'next_state': self.next_states[indices].to(self.device),
            'done': self.dones[indices].to(self.device)
        }
    
    def __len__(self):
        return self.size


# =============================================================================
# PerfRec Trainer (Three-Stage Pipeline)
# =============================================================================

class PerfRecTrainer:
    """Trainer for PerfRec with three-stage pipeline."""
    
    def __init__(self, config: PerfRecConfig, replay_buffer: ReplayBuffer):
        self.config = config
        self.replay_buffer = replay_buffer
        self.device = config.device
        
        # Initialize components
        self.flow_policy = FlowBCPolicy(config).to(self.device)
        self.q_networks = TwinQNetwork(config).to(self.device)
        self.q_networks_target = deepcopy(self.q_networks)
        self.one_step_policy = OneStepPolicy(config).to(self.device)
        
        # Freeze target networks
        for param in self.q_networks_target.parameters():
            param.requires_grad = False
        
        # Optimizers (will be set for each stage)
        self.flow_optimizer = None
        self.q_optimizer = None
        self.policy_optimizer = None
        
        # Advantage threshold
        self.advantage_threshold = 0.0
        
        # Training history
        self.history = {
            'flow_loss': [],
            'q_loss': [],
            'policy_loss': [],
            'q_guidance_loss': [],
            'distillation_loss': []
        }
    
    # =========================================================================
    # Stage 1: Flow Policy Training
    # =========================================================================
    
    def train_flow_policy(self, num_iterations: int, log_every: int = 1000) -> Dict[str, List[float]]:
        """Stage 1: Train the flow-matching BC policy."""
        print("=" * 60)
        print("Stage 1: Training Flow Policy")
        print("=" * 60)
        
        self.flow_optimizer = torch.optim.Adam(
            self.flow_policy.parameters(),
            lr=self.config.learning_rate
        )
        
        self.flow_policy.train()
        flow_losses = []
        
        for iteration in range(num_iterations):
            batch = self.replay_buffer.sample(self.config.batch_size)
            state = batch['state']
            action = batch['action']
            
            # Compute flow matching loss
            loss = self.flow_policy.compute_loss(state, action)
            
            # Update
            self.flow_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.flow_policy.parameters(), max_norm=1.0)
            self.flow_optimizer.step()
            
            flow_losses.append(loss.item())
            self.history['flow_loss'].append(loss.item())
            
            if (iteration + 1) % log_every == 0:
                avg_loss = np.mean(flow_losses[-log_every:])
                print(f"  Iteration {iteration + 1}/{num_iterations} | Flow Loss: {avg_loss:.4f}")
        
        print(f"Stage 1 Complete. Final Flow Loss: {np.mean(flow_losses[-1000:]):.4f}")
        return {'flow_loss': flow_losses}
    
    # =========================================================================
    # Stage 2: Q-Network Training
    # =========================================================================
    
    def train_q_networks(self, num_iterations: int, log_every: int = 1000) -> Dict[str, List[float]]:
        """Stage 2: Train the twin Q-networks with frozen flow policy."""
        print("=" * 60)
        print("Stage 2: Training Q-Networks")
        print("=" * 60)
        
        # Freeze flow policy
        self.flow_policy.eval()
        for param in self.flow_policy.parameters():
            param.requires_grad = False
        
        self.q_optimizer = torch.optim.Adam(
            self.q_networks.parameters(),
            lr=self.config.learning_rate
        )
        
        self.q_networks.train()
        q_losses = []
        
        for iteration in range(num_iterations):
            batch = self.replay_buffer.sample(self.config.batch_size)
            state = batch['state']
            action = batch['action']
            reward = batch['reward']
            next_state = batch['next_state']
            done = batch['done']
            
            # Compute Q-values
            q1, q2 = self.q_networks(state, action)
            
            # Compute target using frozen flow policy
            with torch.no_grad():
                z = torch.randn(next_state.shape[0], self.config.action_dim, device=self.device)
                next_action = self.flow_policy.sample(next_state, z)
                
                next_q1, next_q2 = self.q_networks_target(next_state, next_action)
                next_q = torch.min(next_q1, next_q2)
                
                target_q = reward.unsqueeze(-1) + self.config.gamma * (1 - done.unsqueeze(-1)) * next_q
            
            # Compute loss
            q1_loss = F.mse_loss(q1, target_q)
            q2_loss = F.mse_loss(q2, target_q)
            q_loss = (q1_loss + q2_loss) / 2
            
            # Update
            self.q_optimizer.zero_grad()
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_networks.parameters(), max_norm=1.0)
            self.q_optimizer.step()
            
            # Soft update target networks
            self._soft_update_target()
            
            q_losses.append(q_loss.item())
            self.history['q_loss'].append(q_loss.item())
            
            if (iteration + 1) % log_every == 0:
                avg_loss = np.mean(q_losses[-log_every:])
                print(f"  Iteration {iteration + 1}/{num_iterations} | Q Loss: {avg_loss:.4f}")
        
        print(f"Stage 2 Complete. Final Q Loss: {np.mean(q_losses[-1000:]):.4f}")
        return {'q_loss': q_losses}
    
    def _soft_update_target(self):
        """Soft update of target Q-networks."""
        tau = self.config.tau
        for param, target_param in zip(
            self.q_networks.parameters(),
            self.q_networks_target.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    # =========================================================================
    # Stage 3: One-Step Policy Training
    # =========================================================================
    
    def train_one_step_policy(self, num_iterations: int, log_every: int = 1000) -> Dict[str, List[float]]:
        """Stage 3: Train the advantage-conditioned one-step policy."""
        print("=" * 60)
        print("Stage 3: Training One-Step Policy")
        print("=" * 60)
        
        # Freeze flow policy and Q-networks
        self.flow_policy.eval()
        self.q_networks.eval()
        for param in self.flow_policy.parameters():
            param.requires_grad = False
        for param in self.q_networks.parameters():
            param.requires_grad = False
        
        self.policy_optimizer = torch.optim.Adam(
            self.one_step_policy.parameters(),
            lr=self.config.learning_rate
        )
        
        # Compute initial advantage threshold
        self._update_advantage_threshold()
        
        self.one_step_policy.train()
        policy_losses = []
        q_guid_losses = []
        distill_losses = []
        
        for iteration in range(num_iterations):
            batch = self.replay_buffer.sample(self.config.batch_size)
            state = batch['state']
            action = batch['action']
            
            batch_size = state.shape[0]
            z = torch.randn(batch_size, self.config.action_dim, device=self.device)
            
            # Get distillation target from frozen flow policy
            with torch.no_grad():
                flow_action = self.flow_policy.sample(state, z)
            
            # Compute advantage and indicator
            with torch.no_grad():
                q_value = self.q_networks.q_min(state, action)
                v_value = self._estimate_value(state)
                advantage = (q_value - v_value).squeeze(-1)
                indicator = (advantage > self.advantage_threshold).long()
            
            # Q-guidance loss: maximize Q for I=1 actions
            action_positive = self.one_step_policy(
                state, z, torch.ones(batch_size, device=self.device, dtype=torch.long)
            )
            q_positive = self.q_networks.q_min(state, action_positive)
            q_guidance_loss = -q_positive.mean()
            
            # Distillation loss: match flow policy output
            one_step_action = self.one_step_policy(state, z, indicator)
            distillation_loss = F.mse_loss(one_step_action, flow_action)
            
            # Total loss
            policy_loss = q_guidance_loss + self.config.distillation_coef * distillation_loss
            
            # Update
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.one_step_policy.parameters(), max_norm=1.0)
            self.policy_optimizer.step()
            
            policy_losses.append(policy_loss.item())
            q_guid_losses.append(q_guidance_loss.item())
            distill_losses.append(distillation_loss.item())
            
            self.history['policy_loss'].append(policy_loss.item())
            self.history['q_guidance_loss'].append(q_guidance_loss.item())
            self.history['distillation_loss'].append(distillation_loss.item())
            
            # Periodically update advantage threshold
            if (iteration + 1) % 1000 == 0:
                self._update_advantage_threshold()
            
            if (iteration + 1) % log_every == 0:
                avg_policy = np.mean(policy_losses[-log_every:])
                avg_q_guid = np.mean(q_guid_losses[-log_every:])
                avg_distill = np.mean(distill_losses[-log_every:])
                print(f"  Iteration {iteration + 1}/{num_iterations} | "
                      f"Policy Loss: {avg_policy:.4f} | "
                      f"Q-Guid: {avg_q_guid:.4f} | "
                      f"Distill: {avg_distill:.4f}")
        
        print(f"Stage 3 Complete. Final Policy Loss: {np.mean(policy_losses[-1000:]):.4f}")
        return {
            'policy_loss': policy_losses,
            'q_guidance_loss': q_guid_losses,
            'distillation_loss': distill_losses
        }
    
    def _estimate_value(self, state: torch.Tensor) -> torch.Tensor:
        """Estimate V(s) by sampling from flow policy."""
        batch_size = state.shape[0]
        v_samples = []
        
        for _ in range(self.config.num_value_samples):
            z = torch.randn(batch_size, self.config.action_dim, device=self.device)
            sampled_action = self.flow_policy.sample(state, z)
            v_sample = self.q_networks.q_min(state, sampled_action)
            v_samples.append(v_sample)
        
        v_value = torch.stack(v_samples, dim=0).mean(dim=0)
        return v_value
    
    def _update_advantage_threshold(self):
        """Update advantage threshold based on percentile."""
        # Sample a batch to compute advantages
        batch = self.replay_buffer.sample(min(5000, len(self.replay_buffer)))
        state = batch['state']
        action = batch['action']
        
        with torch.no_grad():
            q_value = self.q_networks.q_min(state, action)
            v_value = self._estimate_value(state)
            advantages = (q_value - v_value).squeeze(-1)
            
            self.advantage_threshold = torch.quantile(
                advantages,
                self.config.advantage_threshold_percentile / 100.0
            ).item()
        
        print(f"  Updated advantage threshold: {self.advantage_threshold:.4f}")
    
    # =========================================================================
    # Full Training Pipeline
    # =========================================================================
    
    def train(self) -> Dict[str, List[float]]:
        """Run the complete three-stage training pipeline."""
        print("\n" + "=" * 60)
        print("PerfRec Training Pipeline")
        print("=" * 60 + "\n")
        
        # Stage 1: Flow Policy
        self.train_flow_policy(self.config.flow_iterations)
        
        # Stage 2: Q-Networks
        self.train_q_networks(self.config.q_iterations)
        
        # Stage 3: One-Step Policy
        self.train_one_step_policy(self.config.policy_iterations)
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60 + "\n")
        
        return self.history
    
    # =========================================================================
    # Inference
    # =========================================================================
    
    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """Select action using the one-step policy with I=1."""
        self.one_step_policy.eval()
        
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        
        if deterministic:
            z = torch.zeros(1, self.config.action_dim, device=self.device)
        else:
            z = torch.randn(1, self.config.action_dim, device=self.device)
        
        action = self.one_step_policy.sample(state_tensor, indicator=1, z=z)
        
        return action.squeeze(0).cpu().numpy()
    
    # =========================================================================
    # Save / Load
    # =========================================================================
    
    def save(self, path: str):
        """Save all model components."""
        torch.save({
            'flow_policy': self.flow_policy.state_dict(),
            'q_networks': self.q_networks.state_dict(),
            'q_networks_target': self.q_networks_target.state_dict(),
            'one_step_policy': self.one_step_policy.state_dict(),
            'advantage_threshold': self.advantage_threshold,
            'config': self.config,
            'history': self.history
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load all model components."""
        checkpoint = torch.load(path, map_location=self.device)
        self.flow_policy.load_state_dict(checkpoint['flow_policy'])
        self.q_networks.load_state_dict(checkpoint['q_networks'])
        self.q_networks_target.load_state_dict(checkpoint['q_networks_target'])
        self.one_step_policy.load_state_dict(checkpoint['one_step_policy'])
        self.advantage_threshold = checkpoint['advantage_threshold']
        self.history = checkpoint['history']
        print(f"Model loaded from {path}")