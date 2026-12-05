import torch
from tensordict import TensorDict

from src.models.gammastar import GammaStar
from src.SC2.environment import SC2Env


def main():
    # Gamma* self play replay script

    device  = "cuda" if torch.cuda.is_available() else "cpu"

    env    = SC2Env()
    env.launch()

    model = GammaStar(1, 16, device).to(device)
    model.load_state_dict(torch.load("runs/.../gammastar.pt", map_location=device))

    try:
        observation = env.reset()
        h_0 = c_0   = torch.zeros(2, model.d3, device=device)

        done = False
        while not done:
            with torch.no_grad():
                # forward pass
                *_, action, selection, target, position, _, h_1, c_1 = model(observation.reshape(-1).to(device), h_0, c_0)
                h_0 = h_1
                c_0 = c_1

            # Orders
            orders = TensorDict({"action": action,
                                 "selection": selection,
                                 "target": target,
                                 "position": position}, batch_size=[2])
            observation.update(orders.reshape(2))
            transition, observation = env.step_and_maybe_reset(observation)
            done = transition["next", "done"].any()
        
        # Save the game into a replay
        env.save_replay("runs/.../gammastar.SC2Replay")

    finally:
        env.close()


if __name__ == "__main__":
    main()