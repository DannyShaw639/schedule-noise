"""
===============================================================================
PPO Training Script - Noise-Adaptive Work Scheduler
===============================================================================

This script trains a PPO (Proximal Policy Optimization) agent to learn
optimal work scheduling in environments with variable noise levels.

THE PROBLEM
-----------
The agent must decide at each timestep whether to:
    - WORK (action 0): Focus on productive tasks
    - BREAK (action 1): Take a rest/break
    - IDLE (action 2): Do nothing

The environment has varying noise levels. Working during quiet periods
yields high productivity, while working during noisy periods leads to
poor performance and frustration.

PPO TRAINING PROCESS
--------------------
1. Initialize the actor-critic network with random weights
2. Collect rollouts by interacting with the environment
3. Compute advantages using Generalized Advantage Estimation (GAE)
4. Update the policy using the clipped surrogate objective
5. Repeat until convergence

HYPERPARAMETERS
---------------
The hyperparameters below have been tuned for this specific task:

- learning_rate=0.0003: Standard for policy gradient methods
- gamma=0.99: Effective horizon of ~ 100 steps
- gae_lambda=0.95: Moderate bias-variance balance
- clip_epsilon=0.2: Standard PPO constraint
- n_epochs=10: Multiple passes per rollout
- n_steps=2048: Steps between policy updates

USAGE
-----
    python C_train_agent.py

This will:
1. Generate training data (if not already present)
2. Train the PPO agent for 500,000 timesteps
3. Save the model and training history
4. Display training progress

===============================================================================
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

# Import our custom PPO implementation
from ppo_agent import PPOAgent
from B_scheduler_env import NoiseSchedulerEnv
from Ai_generate_data import generate_noise_data

# =============================================================================
# CONFIGURATION
# =============================================================================

# Training Configuration
TOTAL_TIMESTEPS = 500_000  # Total environment steps for training
LOG_INTERVAL = 20          # How often to print progress (in updates)

# PPO Hyperparameters
# These have been tuned for optimal performance on the noise scheduling task
HYPERPARAMETERS = {
    'learning_rate': 0.0003,    # Standard for policy gradient methods
    'gamma': 0.99,              # Effective horizon of ~ 100 steps
    'gae_lambda': 0.95,         # Moderate bias-variance balance
    'clip_epsilon': 0.2,        # Standard PPO constraint
    'value_coef': 0.5,          # Balances policy and value learning
    'entropy_coef': 0.01,       # Mild exploration pressure
    'n_epochs': 10,             # Multiple passes per rollout
    'batch_size': 64,           # Mini-batch for gradient estimates
    'n_steps': 2048,            # Steps between policy updates
    'max_grad_norm': 0.5        # Gradient clipping threshold
}

# File paths
DATA_FILE = 'noise_data.csv'
MODEL_PATH = 'ppo_noise_scheduler'
LOG_DIR = 'logs'

# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train_ppo_agent():
    """
    Train a PPO agent on the noise scheduling task.

    This function orchestrates the complete training pipeline:
    1. Setup directories and data
    2. Initialize environment and agent
    3. Train the agent
    4. Save model and visualize results
    """

    print("\n" + "="*70)
    print("   PPO TRAINING - Noise-Adaptive Work Scheduler")
    print("   Custom Implementation from Scratch (PyTorch)")
    print("="*70)

    # =========================================================================
    # STEP 1: Setup directories
    # =========================================================================
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    # =========================================================================
    # STEP 2: Generate training data if needed
    # =========================================================================
    if not os.path.exists(DATA_FILE):
        print("\nGenerating training data...")
        generate_noise_data(mode='TRAIN', output_file=DATA_FILE)
    else:
        print(f"\nUsing existing training data: {DATA_FILE}")

    # =========================================================================
    # STEP 3: Initialize environment
    # =========================================================================
    print("\nInitializing environment...")
    env = NoiseSchedulerEnv(data_file=DATA_FILE)

    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    print(f"  Data length: {len(env.data)} timesteps")

    # =========================================================================
    # STEP 4: Initialize PPO agent
    # =========================================================================
    print("\nInitializing PPO agent with hyperparameters:")
    for key, value in HYPERPARAMETERS.items():
        print(f"  {key}: {value}")

    agent = PPOAgent(env, **HYPERPARAMETERS)

    # Print network architecture
    print("\nNetwork Architecture:")
    print(agent.policy)

    # =========================================================================
    # STEP 5: Train the agent
    # =========================================================================
    print(f"\nStarting training for {TOTAL_TIMESTEPS:,} timesteps...")
    print("This may take a few minutes...\n")

    agent.train(
        total_timesteps=TOTAL_TIMESTEPS,
        log_interval=LOG_INTERVAL,
        verbose=1
    )

    # =========================================================================
    # STEP 6: Save the trained model
    # =========================================================================
    print("\nSaving trained model...")
    agent.save(MODEL_PATH)

    # =========================================================================
    # STEP 7: Save training metrics to CSV (for compatibility with old scripts)
    # =========================================================================
    save_training_log_csv(agent)

    # =========================================================================
    # STEP 8: Generate training visualizations
    # =========================================================================
    print("\nGenerating training visualizations...")
    plot_training_curves(agent)

    # =========================================================================
    # STEP 9: Print final summary
    # =========================================================================
    print_training_summary(agent)

    return agent


def save_training_log_csv(agent):
    """
    Save training log in CSV format compatible with original evaluation scripts.

    This creates a monitor.csv file that mimics the format used by
    Stable-Baselines3, allowing existing visualization code to work.
    """
    import pandas as pd

    # Create log data in SB3-compatible format
    history = agent.training_history

    if len(history['episode_rewards']) > 0:
        log_data = {
            'r': history['episode_rewards'],  # Episode rewards
            'l': history['episode_lengths'],  # Episode lengths
            't': history['timesteps']         # Timesteps
        }

        df = pd.DataFrame(log_data)

        # Save with header comment (SB3 format)
        log_path = os.path.join(LOG_DIR, 'training_log.monitor.csv')
        with open(log_path, 'w') as f:
            f.write('# {"t_start": 0, "env_id": "NoiseScheduler"}\n')
        df.to_csv(log_path, mode='a', index=False)

        print(f"  Training log saved to: {log_path}")


def plot_training_curves(agent):
    """
    Generate comprehensive training visualization plots.

    Creates a 2x2 figure showing:
    1. Learning curve (episode rewards over time)
    2. Policy loss over training
    3. Value loss over training
    4. Entropy over training
    """
    history = agent.training_history

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=100)
    fig.suptitle('PPO Training Progress', fontsize=14, fontweight='bold')

    # =========================================================================
    # Plot 1: Learning Curve (Episode Rewards)
    # =========================================================================
    ax1 = axes[0, 0]
    if len(history['episode_rewards']) > 0:
        timesteps = history['timesteps']
        rewards = history['episode_rewards']

        # Raw rewards
        ax1.scatter(timesteps, rewards, alpha=0.3, s=10, color='gray', label='Episode Reward')

        # Moving average
        window = max(1, len(rewards) // 20)
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ma_timesteps = timesteps[window-1:]
            ax1.plot(ma_timesteps, moving_avg, color='#2E86AB', linewidth=2, label='Moving Average')

        ax1.set_xlabel('Timesteps')
        ax1.set_ylabel('Episode Reward')
        ax1.set_title('Learning Curve')
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 2: Policy Loss
    # =========================================================================
    ax2 = axes[0, 1]
    if len(history['policy_losses']) > 0:
        ax2.plot(history['policy_losses'], color='#E94F37', linewidth=1.5)
        ax2.set_xlabel('Update')
        ax2.set_ylabel('Policy Loss')
        ax2.set_title('Policy Loss Over Training')
        ax2.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 3: Value Loss
    # =========================================================================
    ax3 = axes[1, 0]
    if len(history['value_losses']) > 0:
        ax3.plot(history['value_losses'], color='#28A745', linewidth=1.5)
        ax3.set_xlabel('Update')
        ax3.set_ylabel('Value Loss')
        ax3.set_title('Value Function Loss Over Training')
        ax3.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 4: Entropy
    # =========================================================================
    ax4 = axes[1, 1]
    if len(history['entropy_losses']) > 0:
        ax4.plot(history['entropy_losses'], color='#9B59B6', linewidth=1.5)
        ax4.set_xlabel('Update')
        ax4.set_ylabel('Entropy')
        ax4.set_title('Policy Entropy Over Training\n(Higher = More Exploration)')
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/ppo_training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("  Training curves saved to: figures/ppo_training_curves.png")

    # =========================================================================
    # Additional Plot: PPO-Specific Metrics
    # =========================================================================
    plot_ppo_metrics(agent)


def plot_ppo_metrics(agent):
    """
    Generate PPO-specific metric visualizations.

    These plots help understand the internal workings of PPO:
    1. Clip fraction: How often the objective was clipped
    2. Explained variance: How well the value function predicts returns
    """
    history = agent.training_history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=100)
    fig.suptitle('PPO Algorithm Metrics', fontsize=12, fontweight='bold')

    # Clip Fraction
    ax1 = axes[0]
    if len(history['clip_fractions']) > 0:
        ax1.plot(history['clip_fractions'], color='#F39C12', linewidth=1.5)
        ax1.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='Target (~0.2)')
        ax1.set_xlabel('Update')
        ax1.set_ylabel('Clip Fraction')
        ax1.set_title('PPO Clipping Frequency\n(Fraction of samples where ratio was clipped)')
        ax1.set_ylim(0, 1)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # Explained Variance
    ax2 = axes[1]
    if len(history['explained_variances']) > 0:
        ax2.plot(history['explained_variances'], color='#3498DB', linewidth=1.5)
        ax2.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Perfect (1.0)')
        ax2.axhline(y=0.0, color='red', linestyle='--', alpha=0.5, label='Random (0.0)')
        ax2.set_xlabel('Update')
        ax2.set_ylabel('Explained Variance')
        ax2.set_title('Value Function Accuracy\n(How well V(s) predicts returns)')
        ax2.set_ylim(-0.5, 1.1)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/ppo_algorithm_metrics.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("  PPO metrics saved to: figures/ppo_algorithm_metrics.png")


def print_training_summary(agent):
    """Print a summary of the training results."""
    history = agent.training_history

    print("\n" + "="*70)
    print("   TRAINING SUMMARY")
    print("="*70)

    print(f"\n  Total timesteps trained: {agent.total_timesteps:,}")
    print(f"  Total episodes completed: {len(history['episode_rewards'])}")

    if len(history['episode_rewards']) > 0:
        rewards = history['episode_rewards']
        print(f"\n  Episode Reward Statistics:")
        print(f"    Final (last 100 eps): {np.mean(rewards[-100:]):.1f}")
        print(f"    Maximum: {np.max(rewards):.1f}")
        print(f"    Minimum: {np.min(rewards):.1f}")

    if len(history['policy_losses']) > 0:
        print(f"\n  Final Loss Values (last update):")
        print(f"    Policy Loss: {history['policy_losses'][-1]:.4f}")
        print(f"    Value Loss: {history['value_losses'][-1]:.4f}")
        print(f"    Entropy: {history['entropy_losses'][-1]:.4f}")

    if len(history['explained_variances']) > 0:
        print(f"\n  Value Function Quality:")
        print(f"    Final Explained Variance: {history['explained_variances'][-1]:.3f}")

    print(f"\n  Model saved to: {MODEL_PATH}.pt")
    print(f"  Training history saved to: {MODEL_PATH}_history.json")
    print(f"  Visualizations saved to: figures/")

    print("\n" + "="*70)
    print("   Training Complete!")
    print("="*70 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Train the agent
    trained_agent = train_ppo_agent()

    # Quick test of the trained agent
    print("\nQuick test of trained agent...")
    env = NoiseSchedulerEnv(data_file=DATA_FILE)
    state, _ = env.reset()

    total_reward = 0
    actions_taken = {0: 0, 1: 0, 2: 0}

    for step in range(1000):  # Test for 1000 steps
        action, info = trained_agent.predict(state, deterministic=True)
        state, reward, done, _, _ = env.step(action)
        total_reward += reward
        actions_taken[action] += 1

        if done:
            break

    print(f"  Test reward (1000 steps): {total_reward:.1f}")
    print(f"  Action distribution:")
    print(f"    WORK:  {actions_taken[0]} ({100*actions_taken[0]/sum(actions_taken.values()):.1f}%)")
    print(f"    BREAK: {actions_taken[1]} ({100*actions_taken[1]/sum(actions_taken.values()):.1f}%)")
    print(f"    IDLE:  {actions_taken[2]} ({100*actions_taken[2]/sum(actions_taken.values()):.1f}%)")

# Minor comment: appended to create a small commit (no functional change)
