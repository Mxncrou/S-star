import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.models.gammastar import GammaStar
from src.SC2.environment import SC2Env


def stack(observation):
    # Stack the observation as 2 batches (one per player)
    return {key: np.stack([np.asarray(observation[pid][key], np.float32) for pid in (1, 2)]) for key in observation[1]}


def main():
    # Gamma* self play training script
    n_steps = 5_000_000
    horizon = 1600
    device  = "cuda" if torch.cuda.is_available() else "cpu"

    env    = SC2Env()
    model  = GammaStar(n_steps, horizon, device).to(device)
    writer = SummaryWriter()

    try:
        env.launch()
        observation = stack(env.reset())

        h_0, c_0    = torch.zeros(2, model.d3, device=device), torch.zeros(2, model.d3, device=device)
        
        for step in tqdm(range(n_steps)):

            with torch.no_grad():
                inputs   = {key: torch.as_tensor(value, device=device) for key, value in observation.items()}

                # forward pass
                action_policy, selection_policy, target_policy, position_policy, action, selection, target, position, value, h_1, c_1 = model(inputs, h_0, c_0)
                
                # Get log prob (maybe displace that in ppo and log policies in the batch later)
                i        = (action[..., None] == model.actions_ids).long().argmax(-1) # Turn the ability id into an index
                log_prob = action_policy.log_prob(i) + selection_policy.log_prob(selection).sum(-1) * (i > 0) + position_policy.log_prob(position) * (action == 3794) + target_policy.log_prob(target) * (action == 3674)

            # Orders
            actions = [(action, selection, target, position) if action else [] for action, selection, target, position in zip(action.tolist(), selection.bool().tolist(), target.tolist(), position.tolist())]
            next_observation, reward, done = env.step(actions)

            model.store(**observation,
                        h_0=h_0.cpu().numpy(),
                        c_0=c_0.cpu().numpy(),
                        action=action.cpu().numpy(),
                        selection=selection.cpu().numpy(),
                        target=target.cpu().numpy(),
                        position=position.cpu().numpy(),
                        log_prob=log_prob.cpu().numpy(),
                        value=value.cpu().numpy(),
                        reward=np.array(reward, np.float32),
                        done=np.full(2, done))


            if done:
                observation = stack(env.reset())
                h_0, c_0    = torch.zeros_like(h_0), torch.zeros_like(c_0)

            else:
                observation = stack(next_observation)
                h_0, c_0    = h_1, c_1

            # When horizon is achieved, the model learn
            if model.full:
                inputs  = {key: torch.as_tensor(value, device=device) for key, value in observation.items()}
                metrics = model.update(inputs, h_0, c_0)
                for name, scalar in metrics.items():
                    writer.add_scalar(name, scalar, step)
                torch.save(model.state_dict(), f"{writer.log_dir}/gammastar.pt")

    finally:
        env.close()
        writer.close()


if __name__ == "__main__":
    main()
