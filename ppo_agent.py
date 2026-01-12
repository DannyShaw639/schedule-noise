"""
===============================================================================
PROXIMAL POLICY OPTIMIZATION (PPO) - Custom Implementation from Scratch
===============================================================================

This module implements PPO, a state-of-the-art policy gradient algorithm for
reinforcement learning, entirely from scratch using PyTorch.

PPO was introduced by Schulman et al. (2017) at OpenAI and has become one of
the most widely used RL algorithms due to its:
    - Simplicity of implementation
    - Good sample efficiency
    - Reliable performance across diverse tasks

THEORETICAL BACKGROUND
----------------------

PPO belongs to the family of Policy Gradient methods, which directly optimize
the policy (the mapping from states to actions) rather than learning a value
function and deriving a policy from it.

The key insight of PPO is to constrain policy updates to prevent destructively
large changes that could destabilize training. It does this through a "clipped"
surrogate objective function.

KEY EQUATIONS
-------------

1. POLICY GRADIENT OBJECTIVE (Vanilla):

   L^PG(θ) = E_t [log π_θ(a_t|s_t) * A_t]

   Where:
   - π_θ(a_t|s_t) = probability of taking action a_t in state s_t under policy θ
   - A_t = advantage estimate (how much better this action was than average)

2. PPO CLIPPED OBJECTIVE:

   L^CLIP(θ) = E_t [min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]

   Where:
   - r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)  (probability ratio)
   - ε = clipping parameter (typically 0.2)
   - clip(x, a, b) = max(a, min(x, b))  (clamps x between a and b)

   The min() ensures we take the more pessimistic (conservative) estimate,
   preventing the policy from changing too drastically in a single update.

3. VALUE FUNCTION LOSS:

   L^VF(θ) = (V_θ(s_t) - V_t^target)²

   Where V_t^target is computed using Generalized Advantage Estimation (GAE).

4. ENTROPY BONUS:

   H(π_θ) = -Σ π_θ(a|s) * log(π_θ(a|s))

   Added to encourage exploration by penalizing overly deterministic policies.

5. GENERALIZED ADVANTAGE ESTIMATION (GAE):

   A_t^GAE(γ,λ) = Σ_{l=0}^{∞} (γλ)^l * δ_{t+l}

   Where:
   - δ_t = r_t + γ*V(s_{t+1}) - V(s_t)  (TD error)
   - γ = discount factor (typically 0.99)
   - λ = GAE parameter (typically 0.95)

   GAE provides a smooth trade-off between bias and variance in advantage
   estimation. λ=0 gives high-bias/low-variance (TD(0)), λ=1 gives
   low-bias/high-variance (Monte Carlo).

ALGORITHM OVERVIEW
------------------

1. Collect trajectories using current policy π_θ_old
2. Compute advantages using GAE
3. For K epochs:
   a. Sample mini-batches from collected data
   b. Compute probability ratio r_t(θ)
   c. Compute clipped surrogate loss
   d. Compute value function loss
   e. Compute entropy bonus
   f. Update parameters θ using gradient descent
4. Set π_θ_old ← π_θ
5. Repeat

REFERENCES
----------
- Schulman, J., et al. (2017). "Proximal Policy Optimization Algorithms"
  https://arxiv.org/abs/1707.06347
- Schulman, J., et al. (2015). "High-Dimensional Continuous Control Using
  Generalized Advantage Estimation" https://arxiv.org/abs/1506.02438

===============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import os
import json
from collections import deque


# =============================================================================
# ACTOR-CRITIC NEURAL NETWORK
# =============================================================================

class ActorCritic(nn.Module):
    """
    Combined Actor-Critic Network for PPO.

    ARCHITECTURE OVERVIEW
    ---------------------
    This network has two "heads" sharing a common feature extractor:

    Input (state)
        │
        ▼
    ┌─────────────────────────────────────┐
    │   SHARED FEATURE EXTRACTOR          │
    │   Linear(obs_dim, 64) → ReLU        │
    │   Linear(64, 64) → ReLU             │
    └─────────────────────────────────────┘
        │                   │
        ▼                   ▼
    ┌─────────────┐   ┌─────────────┐
    │   ACTOR     │   │   CRITIC    │
    │ (Policy)    │   │ (Value)     │
    │ Linear(64,  │   │ Linear(64,  │
    │  n_actions) │   │  1)         │
    │     │       │   │     │       │
    │     ▼       │   │     ▼       │
    │  Softmax    │   │  Scalar     │
    │  (probs)    │   │  V(s)       │
    └─────────────┘   └─────────────┘

    WHY SHARED FEATURES?
    --------------------
    - More sample efficient: both heads learn from the same experiences
    - Feature reuse: good state representations help both policy and value
    - Faster training: fewer parameters to learn

    WHY SEPARATE HEADS?
    -------------------
    - Different objectives: actor maximizes expected return, critic minimizes
      prediction error
    - Allows independent capacity for each task if needed

    Parameters
    ----------
    obs_dim : int
        Dimensionality of the observation/state space
    n_actions : int
        Number of discrete actions available
    hidden_dim : int, optional
        Number of neurons in hidden layers (default: 64)
    """

    def __init__(self, obs_dim, n_actions, hidden_dim=64):
        super(ActorCritic, self).__init__()

        # Store dimensions for reference
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim

        # =====================================================================
        # SHARED FEATURE EXTRACTOR
        # =====================================================================
        # These layers learn a good representation of the state that is useful
        # for both predicting the value and choosing actions.
        #
        # We use ReLU activations as they are simple, effective, and help
        # prevent the vanishing gradient problem.

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),  # Input layer
            nn.ReLU(),                        # Non-linearity
            nn.Linear(hidden_dim, hidden_dim), # Hidden layer
            nn.ReLU()                          # Non-linearity
        )

        # =====================================================================
        # ACTOR HEAD (Policy Network)
        # =====================================================================
        # Outputs a probability distribution over actions.
        # The softmax is applied later in the forward() method to allow
        # access to raw logits for numerical stability in loss computation.
        #
        # π_θ(a|s) = softmax(actor_head(shared_features(s)))

        self.actor_head = nn.Linear(hidden_dim, n_actions)

        # =====================================================================
        # CRITIC HEAD (Value Network)
        # =====================================================================
        # Outputs a single scalar: the estimated value V(s) of the current state.
        # This represents the expected cumulative reward from this state onward,
        # following the current policy.
        #
        # V_θ(s) = critic_head(shared_features(s))

        self.critic_head = nn.Linear(hidden_dim, 1)

        # Initialize weights using orthogonal initialization
        # This helps with training stability in RL
        self._init_weights()

    def _init_weights(self):
        """
        Initialize network weights using orthogonal initialization.

        WHY ORTHOGONAL INITIALIZATION?
        ------------------------------
        - Preserves gradient magnitudes during backpropagation
        - Helps prevent vanishing/exploding gradients
        - Commonly used in RL for stable training

        The policy head uses a smaller scale (0.01) to encourage
        initial exploration by making action probabilities more uniform.
        """
        for module in self.shared:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

        # Actor head: small initialization for more uniform initial policy
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.constant_(self.actor_head.bias, 0.0)

        # Critic head: standard initialization
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.critic_head.bias, 0.0)

    def forward(self, state):
        """
        Forward pass through the network.

        Parameters
        ----------
        state : torch.Tensor
            Observation/state tensor of shape (batch_size, obs_dim)

        Returns
        -------
        action_probs : torch.Tensor
            Probability distribution over actions, shape (batch_size, n_actions)
        value : torch.Tensor
            Estimated state value, shape (batch_size, 1)
        """
        # Extract shared features
        features = self.shared(state)

        # Actor: compute action probabilities
        # Softmax converts raw logits to a proper probability distribution
        action_logits = self.actor_head(features)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic: compute state value
        value = self.critic_head(features)

        return action_probs, value

    def get_action_and_value(self, state, action=None):
        """
        Get action, log probability, entropy, and value for a given state.

        This method is used during both:
        1. Rollout collection (action=None): sample a new action
        2. Policy update (action given): evaluate a past action

        Parameters
        ----------
        state : torch.Tensor
            Current state observation
        action : torch.Tensor, optional
            If provided, compute log_prob for this action instead of sampling

        Returns
        -------
        action : torch.Tensor
            The selected action (sampled or provided)
        log_prob : torch.Tensor
            Log probability of the action under current policy: log π_θ(a|s)
        entropy : torch.Tensor
            Entropy of the action distribution: H(π_θ(·|s))
        value : torch.Tensor
            Estimated state value: V_θ(s)
        """
        action_probs, value = self.forward(state)

        # Create a categorical distribution for sampling
        # Categorical distribution: P(X = i) = probs[i]
        dist = Categorical(action_probs)

        if action is None:
            # Sample an action from the distribution
            action = dist.sample()

        # Compute log probability: log π_θ(a|s)
        # This is used in the probability ratio r_t(θ)
        log_prob = dist.log_prob(action)

        # Compute entropy: H(π) = -Σ p(a) * log(p(a))
        # Higher entropy = more exploration (more uniform distribution)
        # Lower entropy = more exploitation (more deterministic)
        entropy = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)


# =============================================================================
# ROLLOUT BUFFER
# =============================================================================

class RolloutBuffer:
    """
    Storage for collected experience during policy rollouts.

    PURPOSE
    -------
    PPO is an on-policy algorithm, meaning it learns from data collected
    using the current policy. The RolloutBuffer stores this data:

    - states:     The observations at each timestep
    - actions:    The actions taken
    - rewards:    The rewards received
    - dones:      Whether the episode ended
    - log_probs:  The log probabilities of actions under the OLD policy
    - values:     The value estimates V(s) under the OLD policy

    After collecting a full rollout, we compute advantages using GAE
    and then use this data to update the policy for multiple epochs.

    WHY STORE OLD LOG PROBS?
    ------------------------
    PPO computes the probability ratio:

        r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
               = exp(log π_θ(a_t|s_t) - log π_θ_old(a_t|s_t))

    We need the old log probs from when the data was collected to compute
    this ratio during the policy update phase.

    Parameters
    ----------
    buffer_size : int
        Maximum number of timesteps to store
    obs_dim : int
        Dimensionality of observations
    device : torch.device
        Device to store tensors on (CPU/GPU)
    """

    def __init__(self, buffer_size, obs_dim, device):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.device = device
        self.reset()

    def reset(self):
        """Clear all stored data and reset position counter."""
        self.states = np.zeros((self.buffer_size, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.buffer_size, dtype=np.int64)
        self.rewards = np.zeros(self.buffer_size, dtype=np.float32)
        self.dones = np.zeros(self.buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(self.buffer_size, dtype=np.float32)
        self.values = np.zeros(self.buffer_size, dtype=np.float32)

        # These will be computed after rollout collection
        self.advantages = np.zeros(self.buffer_size, dtype=np.float32)
        self.returns = np.zeros(self.buffer_size, dtype=np.float32)

        self.pos = 0  # Current position in buffer
        self.full = False  # Whether buffer is full

    def add(self, state, action, reward, done, log_prob, value):
        """
        Add a single transition to the buffer.

        Parameters
        ----------
        state : np.ndarray
            Current state observation
        action : int
            Action taken
        reward : float
            Reward received
        done : bool
            Whether episode terminated
        log_prob : float
            Log probability of action under policy: log π_θ_old(a|s)
        value : float
            Value estimate: V_θ_old(s)
        """
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = float(done)
        self.log_probs[self.pos] = log_prob
        self.values[self.pos] = value

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def compute_returns_and_advantages(self, last_value, gamma=0.99, gae_lambda=0.95):
        """
        Compute returns and advantages using Generalized Advantage Estimation (GAE).

        GAE FORMULA
        -----------
        The advantage at timestep t is computed as:

            A_t^GAE = Σ_{l=0}^{T-t} (γλ)^l * δ_{t+l}

        Where δ_t is the TD error:

            δ_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)

        This can be computed efficiently using backward iteration:

            A_t = δ_t + γλ * (1 - done_t) * A_{t+1}

        INTUITION
        ---------
        - γ (gamma): How much to discount future rewards
          - γ close to 1: Long-term thinking
          - γ close to 0: Short-term / myopic

        - λ (lambda): Bias-variance trade-off in advantage estimation
          - λ = 0: Use only one-step TD error (high bias, low variance)
          - λ = 1: Use full Monte Carlo return (low bias, high variance)
          - λ = 0.95: Good balance (commonly used)

        Parameters
        ----------
        last_value : float
            Value estimate for the state after the last collected transition
            (needed for bootstrapping)
        gamma : float
            Discount factor (default: 0.99)
        gae_lambda : float
            GAE λ parameter (default: 0.95)
        """
        # Extend values array with the bootstrap value
        # This is V(s_T) where T is the timestep after our last collected step
        values = np.append(self.values[:self.pos], last_value)

        # Compute GAE advantages using backward iteration
        gae = 0
        for t in reversed(range(self.pos)):
            # TD error: δ_t = r_t + γ * V(s_{t+1}) * (1 - done) - V(s_t)
            #
            # If done=1 (episode ended), we don't bootstrap from next state
            # because there is no next state to get value from
            delta = (self.rewards[t] +
                     gamma * values[t + 1] * (1 - self.dones[t]) -
                     values[t])

            # GAE: A_t = δ_t + γλ * (1 - done) * A_{t+1}
            gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            self.advantages[t] = gae

        # Returns = Advantages + Values
        # This gives us the target for the value function
        #
        # R_t = A_t + V(s_t)
        #     = δ_t + γλ*(1-d)*A_{t+1} + V(s_t)
        #     = r_t + γ*V(s_{t+1})*(1-d) - V(s_t) + γλ*(1-d)*A_{t+1} + V(s_t)
        #     ≈ r_t + γ*V(s_{t+1}) + ... (discounted sum of rewards)
        self.returns[:self.pos] = self.advantages[:self.pos] + self.values[:self.pos]

    def get_samples(self, batch_size):
        """
        Generate random mini-batches for training.

        WHY MINI-BATCHES?
        -----------------
        - Stochastic gradient descent: updates are more frequent
        - Better generalization: noise acts as regularization
        - Memory efficient: don't need all data in GPU at once

        Parameters
        ----------
        batch_size : int
            Number of samples per mini-batch

        Yields
        ------
        dict
            Mini-batch containing states, actions, old_log_probs,
            advantages, and returns as PyTorch tensors
        """
        # Generate random permutation of indices
        indices = np.random.permutation(self.pos)

        # Normalize advantages (important for stable training!)
        #
        # WHY NORMALIZE?
        # - Makes the scale of advantages consistent across batches
        # - Prevents large advantages from causing huge gradient updates
        # - Standard practice in most PPO implementations
        advantages = self.advantages[:self.pos]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Generate mini-batches
        start_idx = 0
        while start_idx < self.pos:
            batch_indices = indices[start_idx:start_idx + batch_size]

            yield {
                'states': torch.FloatTensor(self.states[batch_indices]).to(self.device),
                'actions': torch.LongTensor(self.actions[batch_indices]).to(self.device),
                'old_log_probs': torch.FloatTensor(self.log_probs[batch_indices]).to(self.device),
                'advantages': torch.FloatTensor(advantages[batch_indices]).to(self.device),
                'returns': torch.FloatTensor(self.returns[batch_indices]).to(self.device),
                'values': torch.FloatTensor(self.values[batch_indices]).to(self.device)
            }

            start_idx += batch_size


# =============================================================================
# PPO AGENT
# =============================================================================

class PPOAgent:
    """
    Proximal Policy Optimization Agent.

    This class implements the complete PPO algorithm, including:
    - Environment interaction and rollout collection
    - GAE-based advantage computation
    - Clipped surrogate objective optimization
    - Training logging and model persistence

    HYPERPARAMETERS GUIDE
    ---------------------

    learning_rate : float (default: 3e-4)
        Step size for gradient descent. Too high causes instability,
        too low causes slow learning. 3e-4 is a good starting point.

    gamma : float (default: 0.99)
        Discount factor for future rewards.
        - 0.99: Agent cares about rewards ~100 steps into the future
        - 0.95: Agent is more short-sighted (~20 steps)

    gae_lambda : float (default: 0.95)
        GAE parameter controlling bias-variance trade-off.
        - 0.95-0.99 works well for most tasks

    clip_epsilon : float (default: 0.2)
        PPO clipping parameter. Constrains how much the policy can change.
        - 0.1: More conservative updates
        - 0.3: More aggressive updates
        - 0.2: Standard choice

    value_coef : float (default: 0.5)
        Weight of value function loss in total loss.
        Balances policy vs value learning.

    entropy_coef : float (default: 0.01)
        Weight of entropy bonus. Higher values encourage more exploration.
        - 0.01: Standard for most tasks
        - 0.05+: For tasks requiring more exploration

    n_epochs : int (default: 10)
        Number of optimization epochs per rollout.
        More epochs = more sample efficiency but risk of overfitting.

    batch_size : int (default: 64)
        Mini-batch size for optimization.

    n_steps : int (default: 2048)
        Number of steps to collect per rollout before updating.
        Larger = more stable gradients but slower updates.

    Parameters
    ----------
    env : gym.Env
        The Gymnasium environment to train on
    **kwargs : dict
        Hyperparameters (see above)
    """

    def __init__(
        self,
        env,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        n_epochs=10,
        batch_size=64,
        n_steps=2048,
        max_grad_norm=0.5,
        device=None
    ):
        # Set device (GPU if available, else CPU)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        print(f"PPO Agent initialized on device: {self.device}")

        # Store environment reference
        self.env = env

        # Extract environment dimensions
        self.obs_dim = env.observation_space.shape[0]
        self.n_actions = env.action_space.n

        # Store hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.n_steps = n_steps
        self.max_grad_norm = max_grad_norm

        # Initialize actor-critic network
        self.policy = ActorCritic(
            self.obs_dim,
            self.n_actions,
            hidden_dim=64
        ).to(self.device)

        # Initialize optimizer (Adam is standard for deep RL)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=learning_rate,
            eps=1e-5  # Small epsilon for numerical stability
        )

        # Initialize rollout buffer
        self.buffer = RolloutBuffer(n_steps, self.obs_dim, self.device)

        # Training statistics
        self.total_timesteps = 0
        self.training_history = {
            'timesteps': [],
            'episode_rewards': [],
            'episode_lengths': [],
            'policy_losses': [],
            'value_losses': [],
            'entropy_losses': [],
            'clip_fractions': [],
            'explained_variances': []
        }

        # Episode tracking
        self.episode_reward = 0
        self.episode_length = 0
        self.episode_rewards_buffer = deque(maxlen=100)

    def collect_rollouts(self, state):
        """
        Collect experience by interacting with the environment.

        This method runs the current policy for n_steps and stores
        all transitions in the rollout buffer.

        ROLLOUT COLLECTION PROCESS
        --------------------------
        For each step:
        1. Get action from policy (with exploration via sampling)
        2. Execute action in environment
        3. Store transition (s, a, r, done, log_prob, value)
        4. Handle episode termination (reset if needed)

        Parameters
        ----------
        state : np.ndarray
            Current state to start rollout from

        Returns
        -------
        state : np.ndarray
            Final state after rollout
        """
        self.buffer.reset()

        for _ in range(self.n_steps):
            # Convert state to tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            # Get action and value from policy (no gradient needed during rollout)
            with torch.no_grad():
                action, log_prob, _, value = self.policy.get_action_and_value(state_tensor)

            # Convert to numpy for environment interaction
            action_np = action.cpu().numpy()[0]
            log_prob_np = log_prob.cpu().numpy()[0]
            value_np = value.cpu().numpy()[0]

            # Execute action in environment
            next_state, reward, terminated, truncated, _ = self.env.step(action_np)
            done = terminated or truncated

            # Store transition in buffer
            self.buffer.add(state, action_np, reward, done, log_prob_np, value_np)

            # Update episode tracking
            self.episode_reward += reward
            self.episode_length += 1
            self.total_timesteps += 1

            # Handle episode termination
            if done:
                self.episode_rewards_buffer.append(self.episode_reward)
                self.training_history['episode_rewards'].append(self.episode_reward)
                self.training_history['episode_lengths'].append(self.episode_length)
                self.training_history['timesteps'].append(self.total_timesteps)

                # Reset episode tracking
                self.episode_reward = 0
                self.episode_length = 0
                next_state, _ = self.env.reset()

            state = next_state

        # Get value estimate for last state (for bootstrapping)
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            _, _, _, last_value = self.policy.get_action_and_value(state_tensor)
            last_value = last_value.cpu().numpy()[0]

        # Compute advantages and returns
        self.buffer.compute_returns_and_advantages(
            last_value,
            self.gamma,
            self.gae_lambda
        )

        return state

    def update(self):
        """
        Update policy using collected rollout data.

        PPO UPDATE ALGORITHM
        --------------------
        For each epoch:
            For each mini-batch:
                1. Compute new action probabilities and values
                2. Compute probability ratio: r(θ) = π_θ(a|s) / π_θ_old(a|s)
                3. Compute clipped surrogate loss
                4. Compute value function loss
                5. Compute entropy bonus
                6. Backpropagate and update parameters

        Returns
        -------
        dict
            Training statistics for this update
        """
        # Track statistics for this update
        policy_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []

        # Multiple epochs over the same data
        for epoch in range(self.n_epochs):
            # Iterate over mini-batches
            for batch in self.buffer.get_samples(self.batch_size):
                # ==============================================================
                # STEP 1: Forward pass through current policy
                # ==============================================================
                # Get current action probabilities, log probs, entropy, and values
                _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(
                    batch['states'],
                    batch['actions']
                )

                # ==============================================================
                # STEP 2: Compute probability ratio
                # ==============================================================
                # r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
                #        = exp(log π_θ - log π_θ_old)
                #
                # We use exp(log_prob_new - log_prob_old) for numerical stability
                # instead of prob_new / prob_old
                ratio = torch.exp(new_log_probs - batch['old_log_probs'])

                # ==============================================================
                # STEP 3: Compute clipped surrogate objective
                # ==============================================================
                # L^CLIP = min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)
                #
                # surr1: unclipped objective
                # surr2: clipped objective
                # We take the minimum (more pessimistic) of the two

                surr1 = ratio * batch['advantages']
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon
                ) * batch['advantages']

                # Negative because we want to MAXIMIZE the objective
                # but PyTorch minimizes by default
                policy_loss = -torch.min(surr1, surr2).mean()

                # Track clipping frequency (useful for debugging)
                clip_fraction = torch.mean(
                    (torch.abs(ratio - 1.0) > self.clip_epsilon).float()
                ).item()

                # ==============================================================
                # STEP 4: Compute value function loss
                # ==============================================================
                # L^VF = (V_θ(s) - V_target)²
                #
                # We can also use clipped value loss (optional, not always better)
                value_loss = F.mse_loss(new_values, batch['returns'])

                # ==============================================================
                # STEP 5: Compute entropy bonus
                # ==============================================================
                # Higher entropy = more exploration
                # We subtract entropy loss because we want to MAXIMIZE entropy
                entropy_loss = -entropy.mean()

                # ==============================================================
                # STEP 6: Total loss and backpropagation
                # ==============================================================
                # L = L^CLIP + c1 * L^VF + c2 * L^entropy
                #
                # Note: entropy_loss is already negative, so we add it
                total_loss = (
                    policy_loss +
                    self.value_coef * value_loss +
                    self.entropy_coef * entropy_loss
                )

                # Backpropagate
                self.optimizer.zero_grad()
                total_loss.backward()

                # Gradient clipping (prevents exploding gradients)
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm
                )

                # Update parameters
                self.optimizer.step()

                # Store statistics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(-entropy_loss.item())  # Store positive entropy
                clip_fractions.append(clip_fraction)

        # Compute explained variance (how well value function predicts returns)
        # EV = 1 - Var(returns - values) / Var(returns)
        # EV = 1 means perfect prediction, EV = 0 means as good as predicting mean
        values = self.buffer.values[:self.buffer.pos]
        returns = self.buffer.returns[:self.buffer.pos]
        explained_var = 1 - np.var(returns - values) / (np.var(returns) + 1e-8)

        # Store training statistics
        stats = {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropy_losses),
            'clip_fraction': np.mean(clip_fractions),
            'explained_variance': explained_var
        }

        self.training_history['policy_losses'].append(stats['policy_loss'])
        self.training_history['value_losses'].append(stats['value_loss'])
        self.training_history['entropy_losses'].append(stats['entropy'])
        self.training_history['clip_fractions'].append(stats['clip_fraction'])
        self.training_history['explained_variances'].append(stats['explained_variance'])

        return stats

    def train(self, total_timesteps, log_interval=10, verbose=1):
        """
        Train the agent for a specified number of timesteps.

        Parameters
        ----------
        total_timesteps : int
            Total number of environment steps to train for
        log_interval : int
            How often to print training progress (in updates)
        verbose : int
            Verbosity level (0: silent, 1: progress updates)

        Returns
        -------
        self
            The trained agent (for method chaining)
        """
        if verbose:
            print(f"\nStarting PPO Training")
            print(f"{'='*60}")
            print(f"Total timesteps: {total_timesteps:,}")
            print(f"Steps per rollout: {self.n_steps}")
            print(f"Epochs per update: {self.n_epochs}")
            print(f"Batch size: {self.batch_size}")
            print(f"{'='*60}\n")

        # Initialize environment
        state, _ = self.env.reset()

        # Calculate number of updates
        n_updates = total_timesteps // self.n_steps

        for update in range(1, n_updates + 1):
            # Collect rollout
            state = self.collect_rollouts(state)

            # Update policy
            stats = self.update()

            # Logging
            if verbose and update % log_interval == 0:
                mean_reward = (np.mean(self.episode_rewards_buffer)
                              if self.episode_rewards_buffer else 0)
                print(f"Update {update}/{n_updates} | "
                      f"Timesteps: {self.total_timesteps:,} | "
                      f"Mean Reward: {mean_reward:.1f} | "
                      f"Policy Loss: {stats['policy_loss']:.4f} | "
                      f"Value Loss: {stats['value_loss']:.4f} | "
                      f"Entropy: {stats['entropy']:.4f}")

        if verbose:
            print(f"\n{'='*60}")
            print(f"Training Complete!")
            print(f"Final Mean Reward: {np.mean(self.episode_rewards_buffer):.1f}")
            print(f"{'='*60}")

        return self

    def predict(self, state, deterministic=True):
        """
        Predict action for a given state.

        Parameters
        ----------
        state : np.ndarray
            Current state observation
        deterministic : bool
            If True, return the most likely action (argmax)
            If False, sample from the action distribution

        Returns
        -------
        action : int
            The selected action
        state_info : dict
            Additional info (action probabilities, value estimate)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action_probs, value = self.policy(state_tensor)

            if deterministic:
                action = torch.argmax(action_probs, dim=-1)
            else:
                dist = Categorical(action_probs)
                action = dist.sample()

        return action.cpu().numpy()[0], {
            'action_probs': action_probs.cpu().numpy()[0],
            'value': value.cpu().numpy()[0][0]
        }

    def save(self, path):
        """
        Save the trained model to disk.

        Saves:
        - Model state dict (network weights)
        - Optimizer state dict
        - Hyperparameters
        - Training history

        Parameters
        ----------
        path : str
            Path to save the model (without extension)
        """
        save_dict = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hyperparameters': {
                'obs_dim': self.obs_dim,
                'n_actions': self.n_actions,
                'learning_rate': self.learning_rate,
                'gamma': self.gamma,
                'gae_lambda': self.gae_lambda,
                'clip_epsilon': self.clip_epsilon,
                'value_coef': self.value_coef,
                'entropy_coef': self.entropy_coef,
                'n_epochs': self.n_epochs,
                'batch_size': self.batch_size,
                'n_steps': self.n_steps
            },
            'training_history': self.training_history,
            'total_timesteps': self.total_timesteps
        }

        torch.save(save_dict, f"{path}.pt")

        # Also save training history as JSON for easy analysis
        with open(f"{path}_history.json", 'w') as f:
            # Convert numpy arrays and numpy scalars to lists/floats for JSON serialization
            history_serializable = {}
            for key, value in self.training_history.items():
                if isinstance(value, np.ndarray):
                    history_serializable[key] = value.tolist()
                elif isinstance(value, list):
                    # Convert any numpy scalar types in lists to Python native types
                    history_serializable[key] = [
                        float(v) if isinstance(v, (np.floating, np.integer)) else v 
                        for v in value
                    ]
                else:
                    history_serializable[key] = value
            json.dump(history_serializable, f, indent=2)

        print(f"Model saved to {path}.pt")
        print(f"Training history saved to {path}_history.json")

    @classmethod
    def load(cls, path, env):
        """
        Load a trained model from disk.

        Parameters
        ----------
        path : str
            Path to the saved model (without extension)
        env : gym.Env
            Environment to associate with the loaded agent

        Returns
        -------
        PPOAgent
            The loaded agent
        """
        save_dict = torch.load(f"{path}.pt", map_location='cpu', weights_only=False)

        # Create agent with saved hyperparameters
        hyperparams = save_dict['hyperparameters']
        agent = cls(
            env,
            learning_rate=hyperparams['learning_rate'],
            gamma=hyperparams['gamma'],
            gae_lambda=hyperparams['gae_lambda'],
            clip_epsilon=hyperparams['clip_epsilon'],
            value_coef=hyperparams['value_coef'],
            entropy_coef=hyperparams['entropy_coef'],
            n_epochs=hyperparams['n_epochs'],
            batch_size=hyperparams['batch_size'],
            n_steps=hyperparams['n_steps']
        )

        # Load model weights
        agent.policy.load_state_dict(save_dict['policy_state_dict'])
        agent.optimizer.load_state_dict(save_dict['optimizer_state_dict'])

        # Load training history
        agent.training_history = save_dict['training_history']
        agent.total_timesteps = save_dict['total_timesteps']

        print(f"Model loaded from {path}.pt")
        print(f"Total timesteps trained: {agent.total_timesteps:,}")

        return agent


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def explained_variance(y_pred, y_true):
    """
    Compute the explained variance.

    EV = 1 - Var(y_true - y_pred) / Var(y_true)

    - EV = 1: Perfect prediction
    - EV = 0: Prediction is as good as predicting the mean
    - EV < 0: Prediction is worse than predicting the mean

    Parameters
    ----------
    y_pred : np.ndarray
        Predicted values
    y_true : np.ndarray
        True values

    Returns
    -------
    float
        Explained variance score
    """
    var_true = np.var(y_true)
    if var_true == 0:
        return np.nan
    return 1 - np.var(y_true - y_pred) / var_true


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Quick test to verify the implementation works
    print("Testing PPO Agent Implementation...")
    print("="*60)

    # Create a simple test environment
    import gymnasium as gym
    env = gym.make('CartPole-v1')

    # Create agent
    agent = PPOAgent(
        env,
        learning_rate=3e-4,
        n_steps=128,
        batch_size=64,
        n_epochs=4
    )

    # Train for a short time
    print("\nTraining for 10,000 timesteps on CartPole-v1...")
    agent.train(total_timesteps=10000, log_interval=5)

    # Test the trained agent
    print("\nTesting trained agent...")
    state, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        action, _ = agent.predict(state, deterministic=True)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated

    print(f"Test episode reward: {total_reward}")
    print("\nImplementation test complete!")

    # Minor comment: appended to create a small commit (no functional change)
