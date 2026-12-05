import torch
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter
from torchrl.envs import ParallelEnv
from tqdm import tqdm

from src.models.gammastar import GammaStar
from src.SC2.environment import SC2Env


def make_env():
    env = SC2Env()
    env.launch()
    return env

def main():
    # Gamma* self play training script
    n_envs = 2
    n_steps = 10_000_000
    horizon = 3200
    n_players = 2 * n_envs

    device  = "cuda" if torch.cuda.is_available() else "cpu"

    env    = ParallelEnv(n_envs, make_env)
    model  = GammaStar(n_steps // n_players, horizon // n_players, device).to(device)
    writer = SummaryWriter()

    try:
        observation = env.reset()
        h_0 = c_0   = torch.zeros(2 * n_envs, model.d3, device=device)

        for step in tqdm(range(n_steps // n_players), unit_scale=n_players, unit="step"):

            with torch.no_grad():
                # forward pass
                action_policy, selection_policy, target_policy, position_policy, action, selection, target, position, value, h_1, c_1 = model(observation.reshape(-1).to(device), h_0, c_0)

                # Get log prob (maybe displace that in ppo and log policies in the batch later)
                log_prob = action_policy.log_prob(action) + selection_policy.log_prob(selection).sum(-1) * (action > 0) + position_policy.log_prob(position) * (action == 2) + target_policy.log_prob(target) * (action == 3)

            # Orders
            orders = TensorDict({"action": action, "selection": selection, "target": target, "position": position}, batch_size=[2 * n_envs])
            observation.update(orders.reshape(n_envs, 2))
            transition, next_observation = env.step_and_maybe_reset(observation)
            done = transition["next", "done"].reshape(-1)

            model.store(**observation.select("tick", "map", "team", "adversary").reshape(-1),
                        h_0        = h_0.cpu(),
                        c_0        = c_0.cpu(),
                        action     = action.cpu(),
                        selection  = selection.cpu(),
                        target     = target.cpu(),
                        position   = position.cpu(),
                        log_prob   = log_prob.cpu(),value=value.cpu(),                        
                        reward     = transition["next", "reward"].reshape(-1),
                        done       = done,
                        terminated = transition["next"]["terminated"].reshape(-1))

            # Reset memory on envs that restarted
            keep        = (~done).to(device)[:, None]
            observation = next_observation
            h_0, c_0    = h_1 * keep, c_1 * keep

            # When horizon is achieved, the model learn
            if model.full:
                metrics = model.update(observation.reshape(-1).to(device), h_0, c_0)
                for name, scalar in metrics.items():
                    writer.add_scalar(name, scalar, step * n_players)
                torch.save(model.state_dict(), f"{writer.log_dir}/gammastar.pt")

    finally:
        env.close()
        writer.close()


if __name__ == "__main__":
    main()