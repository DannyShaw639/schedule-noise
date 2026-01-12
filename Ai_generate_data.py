import pandas as pd
import numpy as np

OUTPUT_FILE = 'noise_data.csv'
TIMESTEP_MINUTES = 5
DAYS = 60  # Increased days for better training data
TOTAL_STEPS = DAYS * 24 * (60 // TIMESTEP_MINUTES)

# --- CONFIGURATION ---
# Change this variable to switch between Training data and specific Test Scenarios
# Options: 'TRAIN', 'TEST_MIDDAY', 'TEST_ERRATIC', 'TEST_SUSTAINED', 'TEST_SPIKES'
MODE = 'TEST_SPIKES'

def generate_noise_data(mode=None, output_file=None):
    """Generate noise data for training or testing.
    
    Args:
        mode: Override the global MODE setting (optional)
        output_file: Override the default output filename (optional)
    """
    use_mode = mode if mode else MODE
    use_output = output_file if output_file else OUTPUT_FILE
    
    print(f"Generating data in [{use_mode}] mode over {DAYS} days...")
    
    # 1. Setup Time Index
    time_index = pd.date_range(start='2025-01-01', periods=TOTAL_STEPS, freq=f'{TIMESTEP_MINUTES}min')
    df = pd.DataFrame(index=time_index)
    df['DayOfWeek'] = df.index.dayofweek
    df['Hour'] = df.index.hour
    
    # Initialize Loudness Column
    df['Loudness'] = 0.0

    # Get list of unique days to loop through
    unique_days = df.index.normalize().unique()

    for i, day_date in enumerate(unique_days):
        # Create a mask for the current day
        day_mask = (df.index >= day_date) & (df.index < day_date + pd.Timedelta(days=1))
        steps_in_day = day_mask.sum()
        
        # --- DETERMINE SCENARIO FOR THIS DAY ---
        if use_mode == 'TRAIN':
            scenario = np.random.choice(['MIDDAY', 'ERRATIC', 'SUSTAINED', 'SPIKES'])
            base_vol = np.random.choice([0.1, 0.3, 0.5])
            volatility = np.random.choice([0.02, 0.15])
        
        elif use_mode == 'TEST_MIDDAY':
            scenario = 'MIDDAY'
            base_vol = 0.2
            volatility = 0.05
            
        elif use_mode == 'TEST_ERRATIC':
            scenario = 'ERRATIC'
            base_vol = 0.2
            volatility = 0.1
            
        elif use_mode == 'TEST_SUSTAINED':
            scenario = 'SUSTAINED'
            base_vol = 0.1
            volatility = 0.02
            
        elif use_mode == 'TEST_SPIKES':
            scenario = 'SPIKES'
            base_vol = 0.2
            volatility = 0.05

        # --- GENERATE BASE NOISE ---
        daily_noise = np.random.normal(base_vol, volatility, steps_in_day)

        # --- APPLY SCENARIO LOGIC ---
        
        if scenario == 'MIDDAY':
            x_hours = np.linspace(0, 24, steps_in_day)
            center = 12
            width = np.random.uniform(1.5, 3.0)
            peak_height = np.random.uniform(0.4, 0.8)
            event = peak_height * np.exp(-0.5 * ((x_hours - center) / width) ** 2)
            daily_noise += event

        elif scenario == 'ERRATIC':
            num_bursts = np.random.randint(8, 15)
            for _ in range(num_bursts):
                start_idx = np.random.randint(0, steps_in_day - 40)
                duration = np.random.randint(12, 48)
                intensity = np.random.uniform(0.3, 0.9)
                end_idx = min(start_idx + duration, steps_in_day)
                daily_noise[start_idx:end_idx] += intensity

        elif scenario == 'SUSTAINED':
            duration_hours = np.random.randint(6, 10)
            duration_steps = int((duration_hours * 60) / TIMESTEP_MINUTES)
            start_idx = np.random.randint(0, steps_in_day - duration_steps)
            daily_noise[start_idx : start_idx + duration_steps] += 0.6

        elif scenario == 'SPIKES':
            num_spikes = np.random.randint(20, 50)
            spike_indices = np.random.randint(0, steps_in_day, num_spikes)
            daily_noise[spike_indices] += 1.0

        df.loc[day_mask, 'Loudness'] = daily_noise

    # --- FINAL CLEANUP ---
    df['Loudness'] = df['Loudness'].clip(0, 1.0)
    
    df.to_csv(use_output)
    print(f"Data saved to {use_output} (Mode: {use_mode})")
    return df

# Minor comment: appended to create a small commit (no functional change)