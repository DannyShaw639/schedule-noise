import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np

class NoiseSchedulerEnv(gym.Env):
    def __init__(self, data_file='noise_data.csv'):
        super(NoiseSchedulerEnv, self).__init__()
        self.data = pd.read_csv(data_file)
        self.current_step = 0
        self.max_steps = len(self.data) - 1
        
        self.action_space = spaces.Discrete(3) 
        self.observation_space = spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32)
        self.recent_loudness = np.zeros(3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.recent_loudness = np.zeros(3)
        return self._get_obs(), {}

    def _get_obs(self):
        row = self.data.iloc[self.current_step]
        return np.array([row['Loudness'], np.mean(self.recent_loudness)], dtype=np.float32)

    def step(self, action):
        current_loudness = self.data.iloc[self.current_step]['Loudness']
        reward = 0.0
        
        # --- NEW "PRODUCTIVITY SCORE" LOGIC ---
        # Instead of fixed +100/-100, we scale it.
        
        if action == 0: # WORK
            # If quiet, Reward is High (1.0). If noisy (0.6), Reward is Low (0.4).
            # This creates the "Gradient" of productivity.
            if current_loudness < 0.4:
                productivity = (1.0 - current_loudness) 
                reward = productivity * 10.0 # Scale up for the AI
            else:
                reward = -5.0 # Still a penalty for working in loud noise
                
        elif action == 1: # BREAK
            # Breaks are good if it's loud, bad if it's quiet
            if current_loudness >= 0.4:
                reward = 2.0 
            else:
                reward = -2.0 
        
        elif action == 2: #      IDLE
          reward = -1.0

        # Update State
        self.recent_loudness = np.roll(self.recent_loudness, -1)
        self.recent_loudness[-1] = current_loudness
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        
        return self._get_obs(), reward, terminated, False, {}

# Minor comment: appended to create a small commit (no functional change)