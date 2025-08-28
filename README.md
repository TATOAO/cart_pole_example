# Actor-Critic Algorithm Implementation

This repository contains an implementation of the Actor-Critic algorithm for reinforcement learning, based on the tutorial from [Boyu AI](https://hrl.boyuai.com/chapter/2/actor-critic%E7%AE%97%E6%B3%95).

## Overview

The Actor-Critic algorithm combines the benefits of both value-based and policy-based methods:
- **Actor**: A policy network that learns to select actions
- **Critic**: A value network that learns to evaluate states and guide the actor's learning

## Files

- `actor_critic.py`: Main implementation with PolicyNet, ValueNet, and ActorCritic classes
- `rl_utils.py`: Utility functions for training and visualization
- `requirements.txt`: Python dependencies
- `README.md`: This file

## Setup

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   # or
   .venv\Scripts\activate  # On Windows
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training**:
   ```bash
   python actor_critic.py
   ```

## Environment

The implementation uses the CartPole-v1 environment from Gymnasium (the successor to OpenAI Gym), where the goal is to balance a pole on a cart by moving the cart left or right.

## Algorithm Details

The Actor-Critic algorithm:
1. Uses a policy network (Actor) to select actions based on the current state
2. Uses a value network (Critic) to estimate the value of states
3. Updates both networks using temporal difference learning
4. The critic's temporal difference error guides the actor's policy updates

## Expected Results

The algorithm should converge to a policy that can balance the pole for the maximum 200 steps in the CartPole environment. The training process will show:
- Raw episode returns over time
- Moving average of returns for smoother visualization

## Dependencies

- `gymnasium`: Gymnasium (successor to OpenAI Gym) for reinforcement learning environments
- `torch`: PyTorch for deep learning
- `numpy`: Numerical computing
- `matplotlib`: Plotting and visualization
- `tqdm`: Progress bars for training
