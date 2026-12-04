import numpy as np
import torch

from src.models.gammastar import GammaStar
from src.SC2.environment import SC2Env


def stack(observation):
    # Stack the observation as 2 batches (one per player)
    return {key: np.stack([np.asarray(observation[pid][key], np.float32) for pid in (1, 2)]) for key in observation[1]}


def main():
    # Gamma* self play watching script
    # Needed to initialise the model
    n_steps = 5_000_000
    horizon = 1600
    device  = "cuda" if torch.cuda.is_available() else "cpu"

    env    = SC2Env()
    model  = GammaStar(n_steps, horizon, device).to(device)
    
    model.load_state_dict(torch.load("runs/Dec03_23-27-30_Windows/gammastar.pt", map_location=device))
    model.eval()

    try:
        env.launch()
        observation = stack(env.reset())
        round = 0

        h_0, c_0    = torch.zeros(2, model.d3, device=device), torch.zeros(2, model.d3, device=device)
        
        while round < 5:

            with torch.no_grad():
                inputs   = {key: torch.as_tensor(value, device=device) for key, value in observation.items()}
                *_, action, selection, target, position, _, h_1, c_1 = model(inputs, h_0, c_0, deterministic=False)
                
            # Orders
            actions = [(action, selection, target, position) if action else [] for action, selection, target, position in zip(action.tolist(), selection.bool().tolist(), target.tolist(), position.tolist())]
            next_observation, _, done = env.step(actions)

            if done:
                observation = stack(env.reset())
                h_0, c_0    = torch.zeros_like(h_0), torch.zeros_like(c_0)
                round += 1

            else:
                observation = stack(next_observation)
                h_0, c_0    = h_1, c_1

        env.save_replay("replays/gammastar.SC2Replay")

    finally:
        env.close()


if __name__ == "__main__":
    main()
