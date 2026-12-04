import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.models.gammastar import GammaStar
from src.SC2.environment import SC2Env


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
        observation = env.reset()
        h_0 = c_0   = torch.zeros(2, model.d3, device=device)

        for step in tqdm(range(n_steps)):

            with torch.no_grad():
                # forward pass
                action_policy, selection_policy, target_policy, position_policy, action, selection, target, position, value, h_1, c_1 = model(observation.to(device), h_0, c_0)

                # Get log prob (maybe displace that in ppo and log policies in the batch later)
                log_prob = action_policy.log_prob(action) + selection_policy.log_prob(selection).sum(-1) * (action > 0) + position_policy.log_prob(position) * (action == 2) + target_policy.log_prob(target) * (action == 3)

            # Orders
            observation.update({"action": action, "selection": selection, "target": target, "position": position})
            transition, next_observation = env.step_and_maybe_reset(observation)
            done = transition["next", "done"].squeeze(-1)

            model.store(**observation.select("tick", "map", "team", "adversary"),
                        h_0=h_0.cpu(),
                        c_0=c_0.cpu(),
                        action=action.cpu(),
                        selection=selection.cpu(),
                        target=target.cpu(),
                        position=position.cpu(),
                        log_prob=log_prob.cpu(),value=value.cpu(),                        
                        reward=transition["next", "reward"].squeeze(-1),
                        done=done)

            # Reset memory on envs that restarted
            keep        = (~done).to(device)[:, None]
            observation = next_observation
            h_0, c_0    = h_1 * keep, c_1 * keep

            # When horizon is achieved, the model learn
            if model.full:
                metrics = model.update(observation.to(device), h_0, c_0)
                for name, scalar in metrics.items():
                    writer.add_scalar(name, scalar, step)
                torch.save(model.state_dict(), f"{writer.log_dir}/gammastar.pt")

    finally:
        env.close()
        writer.close()


if __name__ == "__main__":
    main()