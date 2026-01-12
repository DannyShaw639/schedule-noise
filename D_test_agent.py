"""
===============================================================================
PPO Agent Evaluation and Visualization
===============================================================================

This script provides comprehensive evaluation and visualization of the
trained PPO agent, including:

1. Learning curve analysis with convergence detection
2. 24-hour schedule visualization
3. Weekly productivity heatmap
4. PPO-specific training metrics

USAGE
-----
    python D_test_agent.py

Run this AFTER training the agent with C_train_agent.py

===============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.cm import ScalarMappable

# Import custom PPO and environment
from ppo_agent import PPOAgent
from B_scheduler_env import NoiseSchedulerEnv

# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_PATH = 'ppo_noise_scheduler'
DATA_FILE = 'noise_data.csv'
LOG_DIR = 'logs'
FIGURES_DIR = 'figures'


# =============================================================================
# MAIN EVALUATION FUNCTION
# =============================================================================

def main():
    """Run complete evaluation and visualization pipeline."""

    print("\n" + "="*70)
    print("   PPO AGENT EVALUATION")
    print("="*70)

    # Create figures directory
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Load environment and model
    print("\nLoading environment and trained model...")
    env = NoiseSchedulerEnv(data_file=DATA_FILE)
    agent = PPOAgent.load(MODEL_PATH, env)

    # Run simulation to collect behavior data
    print("\nRunning simulation to collect agent behavior...")
    history = run_simulation(env, agent)
    df = pd.DataFrame(history)

    print(f"  Collected {len(df)} timesteps of data")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # Main 3-panel figure
    plot_main_figures(df, agent)

    # PPO-specific analysis
    plot_ppo_analysis(agent)

    # Action probability analysis
    plot_action_analysis(df, agent)

    print("\n" + "="*70)
    print("   Evaluation Complete!")
    print("="*70)
    print(f"\nFigures saved to: {FIGURES_DIR}/")


# =============================================================================
# SIMULATION
# =============================================================================

def run_simulation(env, agent):
    """
    Run the trained agent through the environment and collect behavior data.

    Parameters
    ----------
    env : NoiseSchedulerEnv
        The environment to run in
    agent : PPOAgent
        The trained PPO agent

    Returns
    -------
    list
        List of dictionaries containing timestep data
    """
    obs, _ = env.reset()
    done = False
    history = []

    while not done:
        # Get action from agent
        action, info = agent.predict(obs, deterministic=True)

        # Execute action
        obs, _, terminated, _, _ = env.step(action)
        done = terminated

        # Record data
        current_idx = env.current_step - 1
        loudness = env.data.iloc[current_idx]['Loudness']

        # Calculate productivity score
        if action == 0 and loudness < 0.4:  # Working in quiet
            prod_score = (1.0 - loudness)
        else:
            prod_score = 0.0

        history.append({
            'Day': env.data.iloc[current_idx]['DayOfWeek'],
            'Hour': env.data.iloc[current_idx]['Hour'],
            'Loudness': loudness,
            'Action': action,
            'Productivity': prod_score,
            'ActionProbs': info['action_probs'],
            'Value': info['value']
        })

    return history


# =============================================================================
# MAIN FIGURES
# =============================================================================

def plot_main_figures(df, agent):
    """
    Generate the main 3-panel visualization figure.

    Panel 1: Learning Curve with convergence marker
    Panel 2: 24-hour schedule snapshot
    Panel 3: Weekly productivity heatmap
    """

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), dpi=100)
    plt.subplots_adjust(hspace=0.4)

    # Helper function for colorbar alignment
    def add_phantom_colorbar(ax):
        sm = ScalarMappable(cmap='Greens')
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.ax.set_visible(False)
        cbar.outline.set_visible(False)

    # =========================================================================
    # PLOT 1: Learning Curve
    # =========================================================================
    ax_top = axes[0]
    log_path = os.path.join(LOG_DIR, "training_log.monitor.csv")

    if os.path.exists(log_path):
        try:
            log_df = pd.read_csv(log_path, skiprows=1)
            x = log_df['t'] if 't' in log_df.columns else log_df['l'].cumsum()
            y = log_df['r']

            window = max(1, int(len(y) * 0.1))
            y_moving_avg = y.rolling(window=window).mean()

            ax_top.plot(x, y_moving_avg, color='#2E86AB', linewidth=2,
                       label='Learning Trend', zorder=2)
            ax_top.scatter(x, y, alpha=0.3, color='gray', s=5,
                          label='Episode Reward', zorder=1)

            # Calculate convergence point
            peak_reward = y_moving_avg.max()
            threshold = 0.95 * peak_reward
            convergence_indices = np.where(y_moving_avg >= threshold)[0]

            if len(convergence_indices) > 0:
                conv_idx = convergence_indices[0]
                conv_x = x.iloc[conv_idx]
                label_text = f'Convergence at {int(conv_x):,} timesteps'
                ax_top.axvline(x=conv_x, color='#E94F37', linestyle='--',
                              alpha=0.8, linewidth=2, label=label_text)

            ax_top.set_title("Figure 1: PPO Learning Curve",
                            fontsize=12, fontweight='bold')
            ax_top.set_ylabel("Episode Reward")
            ax_top.set_xlabel("Total Timesteps")
            ax_top.legend(loc='lower right', fontsize='small')
            ax_top.grid(True, alpha=0.3)

            add_phantom_colorbar(ax_top)

        except Exception as e:
            ax_top.text(0.5, 0.5, f"Error loading log: {e}",
                       ha='center', transform=ax_top.transAxes)

    # =========================================================================
    # PLOT 2: 24-Hour Schedule Detail
    # =========================================================================
    ax_mid = axes[1]

    # Get last 24 hours (288 timesteps at 5-min intervals)
    subset = df.iloc[-288:].copy()
    x_hours = np.linspace(0, 24, len(subset))
    subset['Smoothed_Noise'] = subset['Loudness'].rolling(window=3, center=True).mean()

    # Plot noise level
    ax_mid.plot(x_hours, subset['Smoothed_Noise'].values,
                color='#333333', alpha=0.7, linewidth=1.5, label='Noise Level')

    # Plot action regions
    ax_mid.fill_between(x_hours, 0, 1,
                        where=(subset['Action'].values == 0),
                        color='#28A745', alpha=0.25, label='WORK')
    ax_mid.fill_between(x_hours, 0, 1,
                        where=(subset['Action'].values == 1),
                        color='#DC3545', alpha=0.15, label='BREAK')
    ax_mid.fill_between(x_hours, 0, 1,
                        where=(subset['Action'].values == 2),
                        color='#FFC107', alpha=0.25, label='IDLE')

    # Threshold line
    ax_mid.axhline(y=0.4, color='red', linestyle='--', alpha=0.5,
                   linewidth=1.5, label='Focus Threshold')

    # Get day name
    day_idx = subset['Day'].iloc[0]
    day_map = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
    day_name = day_map.get(day_idx, 'Day')

    ax_mid.set_title(f"Figure 2: 24-Hour Schedule (Final {day_name})",
                     fontsize=12, fontweight='bold')
    ax_mid.set_ylabel("Noise Level")
    ax_mid.set_xlabel("Hour of Day")
    ax_mid.set_ylim(0, 1.05)
    ax_mid.set_xlim(0, 24)
    ax_mid.set_xticks(range(0, 25, 2))
    ax_mid.legend(loc='upper right', fontsize='small')
    ax_mid.grid(True, alpha=0.2)

    add_phantom_colorbar(ax_mid)

    # =========================================================================
    # PLOT 3: Weekly Productivity Heatmap
    # =========================================================================
    ax_bot = axes[2]

    pivot_table = df.pivot_table(index='Day', columns='Hour',
                                  values='Productivity', aggfunc='mean')
    day_names = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu',
                 4: 'Fri', 5: 'Sat', 6: 'Sun'}
    pivot_table = pivot_table.rename(index=day_names)

    # Ensure all days present
    for day in ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']:
        if day not in pivot_table.index:
            pivot_table.loc[day] = 0
    pivot_table = pivot_table.reindex(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])

    sns.heatmap(pivot_table, cmap='Greens', linewidths=0.05,
                linecolor='white', vmin=0, vmax=1,
                cbar_kws={'label': 'Productivity (0=Low, 1=High)'}, ax=ax_bot)

    ax_bot.set_title("Figure 3: Weekly Productivity Heatmap",
                     fontsize=12, fontweight='bold')
    ax_bot.set_ylabel("Day of Week")
    ax_bot.set_xlabel("Hour of Day")
    ax_bot.invert_yaxis()

    plt.savefig(f'{FIGURES_DIR}/main_evaluation.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {FIGURES_DIR}/main_evaluation.png")


# =============================================================================
# PPO ANALYSIS
# =============================================================================

def plot_ppo_analysis(agent):
    """
    Generate PPO-specific analysis plots from training history.

    Shows:
    1. Policy loss evolution
    2. Value loss evolution
    3. Entropy over training
    4. Clip fraction analysis
    """

    history = agent.training_history

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=100)
    fig.suptitle('PPO Training Analysis', fontsize=14, fontweight='bold')

    # Policy Loss
    ax1 = axes[0, 0]
    if len(history['policy_losses']) > 0:
        ax1.plot(history['policy_losses'], color='#E94F37', linewidth=1.5)
        ax1.set_xlabel('Update')
        ax1.set_ylabel('Policy Loss')
        ax1.set_title('Policy Loss (L_CLIP)\n'
                     r'$L^{CLIP} = \mathbb{E}[\min(r_t A_t, clip(r_t, 1-\epsilon, 1+\epsilon) A_t)]$')
        ax1.grid(True, alpha=0.3)

    # Value Loss
    ax2 = axes[0, 1]
    if len(history['value_losses']) > 0:
        ax2.plot(history['value_losses'], color='#28A745', linewidth=1.5)
        ax2.set_xlabel('Update')
        ax2.set_ylabel('Value Loss (MSE)')
        ax2.set_title('Value Function Loss\n'
                     r'$L^{VF} = (V_\theta(s) - V^{target})^2$')
        ax2.grid(True, alpha=0.3)

    # Entropy
    ax3 = axes[1, 0]
    if len(history['entropy_losses']) > 0:
        ax3.plot(history['entropy_losses'], color='#9B59B6', linewidth=1.5)
        ax3.set_xlabel('Update')
        ax3.set_ylabel('Entropy')
        ax3.set_title('Policy Entropy\n'
                     r'$H(\pi) = -\sum \pi(a|s) \log \pi(a|s)$')
        ax3.grid(True, alpha=0.3)

        # Add interpretation
        ax3.text(0.98, 0.98, 'Higher = More Exploration\nLower = More Deterministic',
                transform=ax3.transAxes, fontsize=9, va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Clip Fraction
    ax4 = axes[1, 1]
    if len(history['clip_fractions']) > 0:
        ax4.plot(history['clip_fractions'], color='#F39C12', linewidth=1.5)
        ax4.axhline(y=0.2, color='red', linestyle='--', alpha=0.5,
                   label='Target (~0.2)')
        ax4.set_xlabel('Update')
        ax4.set_ylabel('Clip Fraction')
        ax4.set_title('PPO Clipping Frequency\n'
                     '(How often ratio exceeds [1-ε, 1+ε])')
        ax4.set_ylim(0, 0.5)
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR}/ppo_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {FIGURES_DIR}/ppo_analysis.png")


# =============================================================================
# ACTION ANALYSIS
# =============================================================================

def plot_action_analysis(df, agent):
    """
    Analyze and visualize the agent's action selection behavior.

    Shows:
    1. Action distribution by noise level
    2. Value function over different states
    3. Action probability evolution through a day
    """

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=100)
    fig.suptitle('Agent Behavior Analysis', fontsize=14, fontweight='bold')

    # =========================================================================
    # Plot 1: Action Distribution by Noise Level
    # =========================================================================
    ax1 = axes[0, 0]

    # Bin noise levels
    df['NoiseBin'] = pd.cut(df['Loudness'], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                            labels=['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0'])

    action_by_noise = df.groupby(['NoiseBin', 'Action']).size().unstack(fill_value=0)
    action_by_noise = action_by_noise.div(action_by_noise.sum(axis=1), axis=0) * 100

    action_by_noise.plot(kind='bar', ax=ax1, color=['#28A745', '#DC3545', '#FFC107'],
                        width=0.8, edgecolor='white')

    ax1.set_xlabel('Noise Level')
    ax1.set_ylabel('Action Distribution (%)')
    ax1.set_title('Action Selection vs Noise Level\n(Agent learns to work in quiet, break in noisy)')
    ax1.legend(['WORK', 'BREAK', 'IDLE'], loc='upper right')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.axvline(x=1.5, color='red', linestyle='--', alpha=0.5, label='Focus Threshold')
    ax1.grid(True, alpha=0.3, axis='y')

    # =========================================================================
    # Plot 2: Value Function Analysis
    # =========================================================================
    ax2 = axes[0, 1]

    # Group by noise level and get average value estimate
    df['ValueEstimate'] = [h['Value'] for h in [{'Value': v} for v in df['Value'].values]]

    # Create scatter plot of value vs noise
    scatter = ax2.scatter(df['Loudness'], df['Value'],
                          c=df['Action'], cmap='RdYlGn_r',
                          alpha=0.3, s=10)

    ax2.set_xlabel('Noise Level')
    ax2.set_ylabel('Value Estimate V(s)')
    ax2.set_title('Value Function Analysis\n(V(s) should be higher for quiet states)')
    ax2.axvline(x=0.4, color='red', linestyle='--', alpha=0.5, label='Threshold')
    ax2.grid(True, alpha=0.3)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Action (0=Work, 1=Break, 2=Idle)')

    # =========================================================================
    # Plot 3: Hourly Action Distribution
    # =========================================================================
    ax3 = axes[1, 0]

    action_by_hour = df.groupby(['Hour', 'Action']).size().unstack(fill_value=0)
    action_by_hour = action_by_hour.div(action_by_hour.sum(axis=1), axis=0) * 100

    action_by_hour.plot(kind='area', ax=ax3, stacked=True,
                       color=['#28A745', '#DC3545', '#FFC107'], alpha=0.7)

    ax3.set_xlabel('Hour of Day')
    ax3.set_ylabel('Action Distribution (%)')
    ax3.set_title('Action Distribution Throughout Day\n(Shows learned daily schedule pattern)')
    ax3.legend(['WORK', 'BREAK', 'IDLE'], loc='upper right')
    ax3.set_xlim(0, 23)
    ax3.set_ylim(0, 100)
    ax3.grid(True, alpha=0.3)

    # =========================================================================
    # Plot 4: Overall Statistics
    # =========================================================================
    ax4 = axes[1, 1]

    # Calculate overall statistics
    total_steps = len(df)
    work_pct = (df['Action'] == 0).mean() * 100
    break_pct = (df['Action'] == 1).mean() * 100
    idle_pct = (df['Action'] == 2).mean() * 100

    # Productivity metrics
    total_productivity = df['Productivity'].sum()
    avg_productivity = df['Productivity'].mean()

    # Correct decisions
    quiet_work = ((df['Action'] == 0) & (df['Loudness'] < 0.4)).sum()
    quiet_total = (df['Loudness'] < 0.4).sum()
    noisy_break = ((df['Action'] == 1) & (df['Loudness'] >= 0.4)).sum()
    noisy_total = (df['Loudness'] >= 0.4).sum()

    # Create bar chart
    metrics = ['Work %', 'Break %', 'Idle %', 'Correct in Quiet', 'Correct in Noisy']
    values = [work_pct, break_pct, idle_pct,
              100 * quiet_work / max(quiet_total, 1),
              100 * noisy_break / max(noisy_total, 1)]
    colors = ['#28A745', '#DC3545', '#FFC107', '#2E86AB', '#9B59B6']

    bars = ax4.bar(metrics, values, color=colors, edgecolor='white', linewidth=1.5)

    ax4.set_ylabel('Percentage (%)')
    ax4.set_title('Overall Agent Performance Metrics')
    ax4.set_ylim(0, 100)

    # Add value labels
    for bar, val in zip(bars, values):
        ax4.annotate(f'{val:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax4.set_xticklabels(metrics, rotation=15, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR}/action_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {FIGURES_DIR}/action_analysis.png")

# Minor comment: appended to create a small commit (no functional change)

    # Print summary statistics
    print("\n  Agent Performance Summary:")
    print(f"    Total timesteps: {total_steps:,}")
    print(f"    Action distribution: WORK={work_pct:.1f}%, BREAK={break_pct:.1f}%, IDLE={idle_pct:.1f}%")
    print(f"    Total productivity: {total_productivity:.1f}")
    print(f"    Correct decisions in quiet: {100*quiet_work/max(quiet_total,1):.1f}%")
    print(f"    Correct decisions in noisy: {100*noisy_break/max(noisy_total,1):.1f}%")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
