"""
===============================================================================
BIOENGINEERING APPLICATION: PPO for Healthcare Task Scheduling
===============================================================================

This module demonstrates how the PPO-based noise scheduling approach can be
applied to healthcare and bioengineering contexts, specifically for:

1. ICU Nursing Workflow Optimization
2. Rehabilitation Therapy Scheduling
3. Clinical Decision Support

HEALTHCARE PROBLEM MAPPING
--------------------------

Original Problem:
    - Schedule work/break periods around environmental noise
    - "Noise" disrupts productivity

Healthcare Translation:
    - Schedule clinical interventions around patient acuity/stress
    - High acuity/stress periods require different care strategies

STATE SPACE MAPPING
-------------------
Original:
    - Loudness (0-1): Environmental noise level
    - Recent average: Moving average of recent noise

Healthcare:
    - Patient Acuity (0-1): Composite score from vitals, alarms, activity
    - Recent average: Trend in patient condition

ACTION SPACE MAPPING
--------------------
Original:
    Action 0: WORK (focus on productive tasks)
    Action 1: BREAK (rest period)
    Action 2: IDLE (do nothing)

Healthcare (ICU Nursing):
    Action 0: INTERVENTION - Perform critical clinical tasks
             (medication administration, assessments, procedures)
    Action 1: MONITOR - Active monitoring and comfort care
             (frequent checks, patient communication, documentation)
    Action 2: DELEGATE - Administrative tasks or brief handoff
             (charting, coordination, supplies)

REWARD FUNCTION INTERPRETATION
------------------------------
Original:
    - Work in quiet → High productivity
    - Work in noise → Low productivity (penalties)
    - Break in noise → Appropriate response

Healthcare:
    - Intervention when stable → High quality care, thorough assessment
    - Intervention when acute → Rushed, higher error risk
    - Monitor when acute → Appropriate vigilance
    - Monitor when stable → Missed intervention opportunities

CLINICAL RELEVANCE
------------------
This approach has applications in:

1. NURSE STAFFING OPTIMIZATION
   - Predict high-acuity periods
   - Allocate tasks during stable windows
   - Reduce cognitive overload during crises

2. REHABILITATION THERAPY
   - Schedule therapy during patient's optimal alertness
   - Avoid exercises during fatigue or distress
   - Maximize therapeutic outcomes

3. MEDICATION TIMING
   - Optimize drug administration timing
   - Consider patient circadian rhythms
   - Account for procedure schedules

4. OPERATING ROOM SCHEDULING
   - Predict hospital "chaos" levels
   - Schedule elective procedures optimally
   - Reduce cancellations and delays

REFERENCES
----------
- Sutton & Barto (2018). Reinforcement Learning: An Introduction
- Healthcare RL surveys and applications papers

===============================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import core components
from ppo_agent import PPOAgent
from B_scheduler_env import NoiseSchedulerEnv
from Ai_generate_data import generate_noise_data


# =============================================================================
# HEALTHCARE ENVIRONMENT WRAPPER
# =============================================================================

class HealthcareSchedulerEnv(NoiseSchedulerEnv):
    """
    Healthcare-contextualized version of the NoiseSchedulerEnv.

    This wrapper translates the noise scheduling problem into healthcare
    terminology while maintaining identical functionality.

    CLINICAL INTERPRETATION
    -----------------------
    The environment simulates an ICU nurse's decision-making process:

    - STATE: Patient acuity level (0-1 scale)
        0.0-0.2: Stable patient, minimal interventions needed
        0.2-0.4: Mild concerns, routine monitoring
        0.4-0.6: Moderate acuity, increased attention required
        0.6-0.8: High acuity, critical interventions needed
        0.8-1.0: Crisis level, emergency response

    - ACTIONS:
        0 (INTERVENTION): Perform clinical tasks
        1 (MONITOR): Active monitoring, comfort care
        2 (DELEGATE): Administrative, coordination

    - REWARDS:
        Intervention during stability → High care quality
        Intervention during crisis → Rushed, error-prone
        Monitoring during crisis → Appropriate response
    """

    # Clinical terminology mappings
    ACUITY_LABELS = {
        (0.0, 0.2): "Stable",
        (0.2, 0.4): "Mild Concern",
        (0.4, 0.6): "Moderate",
        (0.6, 0.8): "High Acuity",
        (0.8, 1.0): "Critical"
    }

    ACTION_NAMES = {
        0: "INTERVENTION",
        1: "MONITOR",
        2: "DELEGATE"
    }

    ACTION_DESCRIPTIONS = {
        0: "Perform clinical tasks (meds, assessments, procedures)",
        1: "Active monitoring and comfort care",
        2: "Administrative tasks, coordination"
    }

    def __init__(self, data_file='noise_data.csv'):
        """Initialize with healthcare terminology."""
        super().__init__(data_file)

    def get_acuity_label(self, acuity_value):
        """Convert acuity value to clinical label."""
        for (low, high), label in self.ACUITY_LABELS.items():
            if low <= acuity_value < high:
                return label
        return "Critical"

    def interpret_action(self, action):
        """Get clinical interpretation of action."""
        return {
            'name': self.ACTION_NAMES[action],
            'description': self.ACTION_DESCRIPTIONS[action]
        }


# =============================================================================
# HEALTHCARE VISUALIZATION
# =============================================================================

def generate_healthcare_visualization(agent, output_dir='figures'):
    """
    Generate healthcare-contextualized visualizations.

    Creates figures with clinical terminology for the tutorial's
    bioengineering section.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*60)
    print("HEALTHCARE APPLICATION VISUALIZATION")
    print("="*60)

    # Create healthcare environment
    env = HealthcareSchedulerEnv(data_file='noise_data.csv')

    # Run simulation
    print("\nSimulating ICU nurse decision-making...")
    history = run_healthcare_simulation(env, agent)
    df = pd.DataFrame(history)

    # Generate figures
    plot_patient_timeline(df, output_dir)
    plot_clinical_outcomes(df, output_dir)
    plot_care_quality_heatmap(df, output_dir)

    print("\n" + "="*60)
    print("Healthcare visualizations complete!")
    print("="*60)


def run_healthcare_simulation(env, agent):
    """Run simulation with healthcare context tracking."""
    obs, _ = env.reset()
    done = False
    history = []

    while not done:
        # Get action
        action, info = agent.predict(obs, deterministic=True)

        # Execute
        obs, _, terminated, _, _ = env.step(action)
        done = terminated

        # Record with healthcare terminology
        current_idx = env.current_step - 1
        acuity = env.data.iloc[current_idx]['Loudness']

        # Calculate care quality (analogous to productivity)
        if action == 0 and acuity < 0.4:
            care_quality = (1.0 - acuity)  # High quality when stable
        elif action == 1 and acuity >= 0.4:
            care_quality = 0.5  # Appropriate response
        else:
            care_quality = 0.0

        history.append({
            'Day': env.data.iloc[current_idx]['DayOfWeek'],
            'Hour': env.data.iloc[current_idx]['Hour'],
            'PatientAcuity': acuity,
            'AcuityLevel': env.get_acuity_label(acuity),
            'Action': action,
            'ActionName': env.ACTION_NAMES[action],
            'CareQuality': care_quality
        })

    return history


def plot_patient_timeline(df, output_dir):
    """
    Plot patient timeline with clinical interventions.

    Shows a 24-hour view of:
    - Patient acuity levels
    - Nursing interventions
    - Care quality indicators
    """
    print("Generating Patient Timeline...")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=120)
    fig.suptitle('ICU Patient Care Timeline\nPPO-Optimized Nursing Workflow',
                fontsize=14, fontweight='bold')

    # Get last 24 hours
    subset = df.iloc[-288:].copy()
    x_hours = np.linspace(0, 24, len(subset))

    # Top panel: Acuity and interventions
    ax1 = axes[0]

    # Plot acuity
    ax1.fill_between(x_hours, 0, subset['PatientAcuity'],
                     color='#E74C3C', alpha=0.3, label='Patient Acuity')
    ax1.plot(x_hours, subset['PatientAcuity'], color='#C0392B', linewidth=2)

    # Threshold line
    ax1.axhline(y=0.4, color='orange', linestyle='--', linewidth=2,
                label='Stability Threshold')

    # Mark intervention periods
    intervention_mask = subset['Action'] == 0
    for i, (x, is_intervention) in enumerate(zip(x_hours, intervention_mask)):
        if is_intervention:
            ax1.axvline(x=x, color='#27AE60', alpha=0.1, linewidth=3)

    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel('Patient Acuity Level', fontsize=11)
    ax1.set_title('Acuity Levels with Intervention Windows (Green)', fontsize=11)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # Add acuity zone labels
    ax1.text(23.5, 0.9, 'CRITICAL', fontsize=8, ha='right', color='red')
    ax1.text(23.5, 0.6, 'HIGH', fontsize=8, ha='right', color='orange')
    ax1.text(23.5, 0.3, 'MODERATE', fontsize=8, ha='right', color='#F39C12')
    ax1.text(23.5, 0.1, 'STABLE', fontsize=8, ha='right', color='green')

    # Bottom panel: Care quality
    ax2 = axes[1]

    ax2.bar(x_hours, subset['CareQuality'], width=0.1, color='#3498DB', alpha=0.7)
    ax2.set_xlim(0, 24)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Hour of Day', fontsize=11)
    ax2.set_ylabel('Care Quality Score', fontsize=11)
    ax2.set_title('Predicted Care Quality (Higher = Better Patient Outcomes)', fontsize=11)
    ax2.grid(True, alpha=0.3)

    # Calculate statistics
    total_quality = subset['CareQuality'].sum()
    intervention_rate = (subset['Action'] == 0).mean() * 100

    ax2.text(0.02, 0.95, f'Total Care Quality: {total_quality:.1f}\n'
                         f'Intervention Rate: {intervention_rate:.1f}%',
             transform=ax2.transAxes, fontsize=10, va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/healthcare_timeline.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_dir}/healthcare_timeline.png")


def plot_clinical_outcomes(df, output_dir):
    """
    Plot clinical outcome metrics.

    Shows:
    - Action distribution by acuity level
    - Care quality by shift
    - Decision appropriateness
    """
    print("Generating Clinical Outcomes Analysis...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=120)
    fig.suptitle('Clinical Decision Analysis\nPPO-Based Nursing Workflow Optimization',
                fontsize=14, fontweight='bold')

    # Plot 1: Actions by Acuity Level
    ax1 = axes[0, 0]

    df['AcuityBin'] = pd.cut(df['PatientAcuity'],
                             bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                             labels=['Stable', 'Mild', 'Moderate', 'High', 'Critical'])

    action_by_acuity = df.groupby(['AcuityBin', 'ActionName']).size().unstack(fill_value=0)
    action_by_acuity = action_by_acuity.div(action_by_acuity.sum(axis=1), axis=0) * 100

    action_by_acuity.plot(kind='bar', ax=ax1, width=0.8, edgecolor='white',
                          color=['#27AE60', '#3498DB', '#F39C12'])

    ax1.set_xlabel('Patient Acuity Level')
    ax1.set_ylabel('Action Distribution (%)')
    ax1.set_title('Nursing Actions by Patient Acuity\n(INTERVENTION = Clinical Tasks)', fontsize=11)
    ax1.legend(title='Action', loc='upper right')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.grid(True, alpha=0.3, axis='y')

    # Plot 2: Care Quality by Hour
    ax2 = axes[0, 1]

    hourly_quality = df.groupby('Hour')['CareQuality'].mean()
    ax2.bar(hourly_quality.index, hourly_quality.values, color='#3498DB', edgecolor='white')
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('Average Care Quality')
    ax2.set_title('Care Quality Throughout Day\n(When are interventions most effective?)', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    # Plot 3: Shift Performance
    ax3 = axes[1, 0]

    def get_shift(hour):
        if 7 <= hour < 15:
            return 'Day Shift\n(7AM-3PM)'
        elif 15 <= hour < 23:
            return 'Evening Shift\n(3PM-11PM)'
        else:
            return 'Night Shift\n(11PM-7AM)'

    df['Shift'] = df['Hour'].apply(get_shift)
    shift_metrics = df.groupby('Shift').agg({
        'CareQuality': 'sum',
        'PatientAcuity': 'mean'
    }).reset_index()

    x_pos = np.arange(len(shift_metrics))
    width = 0.35

    bars1 = ax3.bar(x_pos - width/2, shift_metrics['CareQuality'],
                    width, label='Total Care Quality', color='#27AE60')
    ax3.set_ylabel('Care Quality', color='#27AE60')
    ax3.tick_params(axis='y', labelcolor='#27AE60')

    ax3_twin = ax3.twinx()
    bars2 = ax3_twin.bar(x_pos + width/2, shift_metrics['PatientAcuity'],
                         width, label='Avg Acuity', color='#E74C3C', alpha=0.7)
    ax3_twin.set_ylabel('Average Acuity', color='#E74C3C')
    ax3_twin.tick_params(axis='y', labelcolor='#E74C3C')

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(shift_metrics['Shift'])
    ax3.set_title('Performance by Nursing Shift', fontsize=11)
    ax3.legend(loc='upper left')
    ax3_twin.legend(loc='upper right')

    # Plot 4: Decision Appropriateness
    ax4 = axes[1, 1]

    # Calculate appropriate decisions
    stable_intervention = ((df['Action'] == 0) & (df['PatientAcuity'] < 0.4)).sum()
    stable_total = (df['PatientAcuity'] < 0.4).sum()
    acute_monitoring = ((df['Action'] == 1) & (df['PatientAcuity'] >= 0.4)).sum()
    acute_total = (df['PatientAcuity'] >= 0.4).sum()

    categories = ['Interventions\nduring Stability', 'Monitoring\nduring Acuity']
    appropriate = [100 * stable_intervention / max(stable_total, 1),
                   100 * acute_monitoring / max(acute_total, 1)]
    colors = ['#27AE60', '#3498DB']

    bars = ax4.bar(categories, appropriate, color=colors, edgecolor='white', linewidth=2)

    for bar, val in zip(bars, appropriate):
        ax4.annotate(f'{val:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax4.set_ylabel('Percentage (%)')
    ax4.set_title('Decision Appropriateness\n(Correct responses to patient state)', fontsize=11)
    ax4.set_ylim(0, 100)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/healthcare_outcomes.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_dir}/healthcare_outcomes.png")


def plot_care_quality_heatmap(df, output_dir):
    """
    Generate weekly care quality heatmap in clinical context.
    """
    print("Generating Care Quality Heatmap...")

    fig, ax = plt.subplots(figsize=(14, 5), dpi=120)

    pivot_table = df.pivot_table(index='Day', columns='Hour',
                                  values='CareQuality', aggfunc='mean')

    day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday',
                 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    pivot_table = pivot_table.rename(index=day_names)

    sns.heatmap(pivot_table, cmap='RdYlGn', linewidths=0.5, linecolor='white',
                vmin=0, vmax=1, ax=ax,
                cbar_kws={'label': 'Care Quality (Higher = Better)'})

    ax.set_title('Weekly Care Quality Heatmap\n'
                'ICU Nursing Workflow Optimization via PPO',
                fontsize=12, fontweight='bold')
    ax.set_xlabel('Hour of Day', fontsize=11)
    ax.set_ylabel('Day of Week', fontsize=11)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(f'{output_dir}/healthcare_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_dir}/healthcare_heatmap.png")


# =============================================================================
# BIOENGINEERING APPLICATIONS SUMMARY
# =============================================================================

def print_bioengineering_summary():
    """Print summary of bioengineering applications."""

    summary = """
    ===============================================================================
    BIOENGINEERING APPLICATIONS OF PPO-BASED SCHEDULING
    ===============================================================================

    1. ICU NURSING WORKFLOW OPTIMIZATION
       ----------------------------------
       Problem: Nurses must balance clinical interventions with patient stability
       Solution: PPO learns optimal intervention timing based on acuity patterns
       Impact: Reduced errors, improved care quality, lower burnout

    2. REHABILITATION THERAPY SCHEDULING
       ----------------------------------
       Problem: Physical therapy effectiveness varies with patient fatigue/alertness
       Solution: PPO optimizes therapy timing around patient condition cycles
       Impact: Better therapeutic outcomes, faster recovery

    3. MEDICATION ADMINISTRATION TIMING
       ----------------------------------
       Problem: Drug effectiveness varies with circadian rhythms and patient state
       Solution: PPO learns optimal administration windows
       Impact: Improved drug efficacy, reduced side effects

    4. OPERATING ROOM SCHEDULING
       ----------------------------------
       Problem: Hospital "chaos" affects surgical outcomes and cancellation rates
       Solution: PPO predicts stable windows for elective procedures
       Impact: Reduced cancellations, better outcomes, efficient resource use

    5. CHRONIC DISEASE MANAGEMENT
       ----------------------------------
       Problem: Patients need interventions timed to disease state fluctuations
       Solution: PPO learns patient-specific intervention patterns
       Impact: Personalized care, better disease control

    RELEVANT RESEARCH
    -----------------
    - "The Health Gym: Synthetic Datasets for Health RL"
    - "Model-Based RL for Glycaemic Control"
    - "Deep Offline RL for Treatment Optimization"
    - "pH-RL: Personalised Healthcare Reinforcement Learning"

    ===============================================================================
    """
    print(summary)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("BIOENGINEERING APPLICATION: Healthcare Scheduling with PPO")
    print("="*60)

    # Print applications summary
    print_bioengineering_summary()

    # Check if model exists
    model_path = 'ppo_noise_scheduler'
    if not os.path.exists(f'{model_path}.pt'):
        print("\nNote: Trained model not found. Run C_train_agent.py first.")
        print("Generating example visualizations with random policy...")

        # Generate sample data
        generate_noise_data(mode='TRAIN', output_file='noise_data.csv')

        # Create environment and run with random policy for demo
        env = HealthcareSchedulerEnv(data_file='noise_data.csv')

        obs, _ = env.reset()
        history = []

        for _ in range(288):  # One day
            action = np.random.choice([0, 1, 2], p=[0.7, 0.25, 0.05])
            obs, _, terminated, _, _ = env.step(action)

            current_idx = env.current_step - 1
            acuity = env.data.iloc[current_idx]['Loudness']

            if action == 0 and acuity < 0.4:
                care_quality = (1.0 - acuity)
            else:
                care_quality = 0.0

            history.append({
                'Day': env.data.iloc[current_idx]['DayOfWeek'],
                'Hour': env.data.iloc[current_idx]['Hour'],
                'PatientAcuity': acuity,
                'AcuityLevel': env.get_acuity_label(acuity),
                'Action': action,
                'ActionName': env.ACTION_NAMES[action],
                'CareQuality': care_quality
            })

            if terminated:
                break

        df = pd.DataFrame(history)

        # Generate basic timeline
        os.makedirs('figures', exist_ok=True)
        plot_patient_timeline(df, 'figures')

    else:
        # Load trained model and generate visualizations
        env = HealthcareSchedulerEnv(data_file='noise_data.csv')
        agent = PPOAgent.load(model_path, env)

        generate_healthcare_visualization(agent, 'figures')

    print("\n" + "="*60)
    print("Healthcare context demonstration complete!")
    print("="*60)
    print("\nThis demonstrates how the PPO noise scheduling approach")
    print("can be applied to healthcare resource optimization.")
    print("\nSee the generated figures in the 'figures/' directory.")

# Minor comment: appended to create a small commit (no functional change)
