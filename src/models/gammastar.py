import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from src.models.utils.building_blocks import CNN, MLP, InvertedCNN


class GammaStar(nn.Module):
    # Gamma* is one of the various micro management agent this project intend to have
    # It a simple lightweight first network:
    # - Apply a shared MLP to each units's embedding + values
    # - Max pool among each groups (allies, enemies)
    # - Put the two synthesis into a dense MLP, along side the normalised tick of the game and the output of a CNN over the map
    # - Put the latent space given into a 1 layer LSTM
    # For the heads:
    # - It first chose the ability to use (None, stop, move or attack)
    # - Then it chose the allied units that will do it
    # - Then another head chose the target (either nothing, a position or a row), this head take back in it's input all the raw observation units

    def __init__(self, n_steps: int, horizon: int, device: str):
        super().__init__()
        
        # -------------------------Some useful variables-------------------------
        self.device = device

        # The scenario itself
        self.n_units    = 19
        self.max_tick   = 2688

        # The map
        self.raw_map_height    = 56
        self.raw_map_width     = 72
        self.latent_map_height = 7
        self.latent_map_width  = 9

        # Actions
        self.register_buffer("actions_ids", torch.tensor([0, 3665, 3794, 3674]))

        # -------------------------      The model      -------------------------
        
        # Variables
        self.embedding_shape        = 4  # Micro maps doesnt use abilities, 4 dimensions is enough
        self.unit_row_shape         = 11 + self.embedding_shape
        self.d1                     = 16 # Hidden dimension of the shared MLP per units
        self.unit_latent_shape      = 8  # Output dimension of the shared MLP per units

        self.core_MLP_input_shape   = 1 + 2 * self.unit_latent_shape + 4 * self.latent_map_height * self.latent_map_width 
        self.d2                     = 32 # Hidden and output dimension of the core MLP
        self.d3                     = 32 # Hidden dimension of the LSTM layer

        self.n_action               = 4
        self.action_embedding_shape = 4

        self.selection_head_input   = self.action_embedding_shape + self.unit_row_shape * self.n_units + self.d3

        self.target_head_input      = self.action_embedding_shape + self.unit_row_shape * self.n_units + self.d3
        self.d4                     = 32 # Hidden dimension of the target head

        # Architecture
        self.embedding              = nn.Embedding(4096, self.embedding_shape)
        self.units_MLP              = MLP(self.unit_row_shape, self.d1, self.unit_latent_shape)
        self.map_cnn                = CNN(3, 4, 4)

        self.core_MLP               = MLP(self.core_MLP_input_shape, self.d2, self.d2)
        self.lstm                   = nn.LSTMCell(self.d2, self.d3)

        policy_init = lambda m: (nn.init.orthogonal_(m.weight, gain=0.01), nn.init.zeros_(m.bias))
        value_init  = lambda m: (nn.init.orthogonal_(m.weight, gain=1.0),  nn.init.zeros_(m.bias))

        self.action_head            = nn.Linear(self.d3, self.n_action).apply(policy_init)
        self.action_embedding       = nn.Embedding(4096, self.action_embedding_shape)
        self.value_head             = nn.Linear(self.d3, 1).apply(value_init)

        self.selection_head_prepare = MLP(self.selection_head_input, self.d4, self.d4)
        self.selection_head         = nn.Linear(self.d4, self.n_units).apply(policy_init)

        self.target_head_prepare    = MLP(self.target_head_input, self.d4, self.d4)
        self.target_head            = nn.Linear(self.d4, self.n_units).apply(policy_init)

        self.position_head_prepare = MLP(self.target_head_input, self.d4, 4 * self.latent_map_height * self.latent_map_width)
        self.position_head         = InvertedCNN(8, 4, 1)

        # -------------------------     The learner     -------------------------

        # Variables
        self.learning_rate   = 2.5e-4
        self.gamma           = 0.997
        self.lam             = 0.95
        self.c1              = 0.5
        self.c2              = 0.001

        self.epsilon_clip   = 0.1
        self.max_grad_norm   = 0.5

        self.epochs          = 4
        self.minibatches     = 4
        self.sequence_length = 16

        self.n_steps         = n_steps
        self.horizon         = horizon
        assert self.horizon % self.sequence_length == 0, "sequence length must divide horizon"

        self.n_updates       = -(-self.n_steps // self.horizon)

        # Rollout
        self.buffer = {
            "tick":      np.zeros((horizon, 2, 1),                                           np.float32),
            "map":       np.zeros((horizon, 2, 3, self.raw_map_height, self.raw_map_width),  np.float32),
            "team":      np.zeros((horizon, 2, self.n_units, 11),                            np.float32),
            "adversary": np.zeros((horizon, 2, self.n_units, 11),                            np.float32),

            "h_0":       np.zeros((horizon, 2, self.d3),                                     np.float32),
            "c_0":       np.zeros((horizon, 2, self.d3),                                     np.float32),

            "action":    np.zeros((horizon, 2),                                              np.int64),
            "selection": np.zeros((horizon, 2, self.n_units),                                np.float32),
            "target":    np.zeros((horizon, 2),                                              np.int64),
            "position":  np.zeros((horizon, 2),                                              np.int64),

            "log_prob":  np.zeros((horizon, 2),                                              np.float32),
            "value":     np.zeros((horizon, 2),                                              np.float32),
            "reward":    np.zeros((horizon, 2),                                              np.float32),
            "done":      np.zeros((horizon, 2),                                              bool),
        }
        self.ptr    = 0

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, eps=1e-5)    
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.n_updates)

    def forward(self, observation, h_0, c_0, action=None, deterministic=False):

        # -------------------------     Observation     -------------------------
        tick            = observation["tick"]
        normalised_tick = tick/self.max_tick

        map       = observation["map"]

        team      = observation["team"]
        adversary = observation["adversary"]

        normalise = lambda v: torch.stack([v[..., 0]/72,         # x
                                           v[..., 1]/56,         # y
                                           v[..., 2]/16,         # z
                                           torch.cos(v[..., 3]), # cos of facing
                                           torch.sin(v[..., 3]), # sin of facing
                                           v[..., 4],            # radius
                                           v[..., 5]/300,        # health 
                                           v[..., 6]/300,        # max health 
                                           v[..., 7]/200,        # shield
                                           v[..., 8]/200,        # max shield
                                           v[..., 9]/4], dim=-1) # weapon cooldown          

        team_types       = team[..., 0].long()
        team_values      = normalise(team[..., 1:]) * (team_types > 0)[..., None]

        adversary_types  = adversary[..., 0].long()
        adversary_values = normalise(adversary[..., 1:]) * (adversary_types > 0)[..., None]

        team_rows      = torch.cat([self.embedding(team_types),      team_values],      dim=-1)
        adversary_rows = torch.cat([self.embedding(adversary_types), adversary_values], dim=-1)

        # -------------------------  The machine think  -------------------------

        # Shared MLP per units then a max pool among the two player
        team_latent      = self.units_MLP(team_rows)      * (team[..., :1]      > 0)
        adversary_latent = self.units_MLP(adversary_rows) * (adversary[..., :1] > 0)

        pooled_team      = team_latent.amax(dim=-2)
        pooled_adversary = adversary_latent.amax(dim=-2)

        # The CNN
        cnned_map = self.map_cnn(map)

        # The core and the LSTM that build the latent representation of the game
        informations = torch.cat([normalised_tick, pooled_team, pooled_adversary, cnned_map.flatten(1)], dim=-1)
        h_1, c_1     = self.lstm(self.core_MLP(informations), (h_0, c_0))

        # Pick an action, sampled as we use auto regressive head, or given when update replays it
        action_policy = Categorical(logits=self.action_head(h_1))
        if action is None:
            action = action_policy.sample() if not deterministic else action_policy.probs.argmax(-1)
        action          = self.actions_ids[action]
        embedded_action = self.action_embedding(action)

        # Pick our units
        selection_input  = torch.cat([embedded_action, team_rows.flatten(1), h_1], dim=-1)
        selection_policy = Bernoulli(logits=self.selection_head(self.selection_head_prepare(selection_input)).masked_fill(team_types == 0, -1e8))
        selection        = selection_policy.sample() if not deterministic else (selection_policy.probs > 0.5).float()

        # Pick a target
        target_input  = torch.cat([embedded_action, adversary_rows.flatten(1), h_1], dim=-1)
        target_policy = Categorical(logits=self.target_head(self.target_head_prepare(target_input)).masked_fill(adversary_types == 0, -1e8))
        target        = target_policy.sample() if not deterministic else target_policy.probs.argmax(-1)

        # Pick a point
        position_input  = self.position_head_prepare(target_input).view(-1, 4, self.latent_map_height, self.latent_map_width)
        position_policy = Categorical(logits=self.position_head(torch.cat([position_input, cnned_map], dim=1)).flatten(1).masked_fill(map[:, 0].flatten(1) == 0, -1e8))
        position        = position_policy.sample() if not deterministic else position_policy.probs.argmax(-1)

        # Value
        value = self.value_head(h_1).squeeze(-1)
        

        return action_policy, selection_policy, target_policy, position_policy, action, selection, target, position, value, h_1, c_1

    @property
    def full(self):
        return self.ptr == self.horizon

    def store(self, **transition):
        # Store values and increase the pointer by one
        for name, value in transition.items():
            self.buffer[name][self.ptr] = value
        self.ptr += 1

    def update(self, observation, h_0, c_0):

        # Get last value for the last observation
        with torch.no_grad():
            *_, last_value, _, _ = self(observation, h_0, c_0)
        last_value = last_value.cpu().numpy()

        # Turns an array into a list of sequences
        seq = lambda x: torch.as_tensor(x).unflatten(0, (self.horizon // self.sequence_length, self.sequence_length)).transpose(1, 2).flatten(0, 1).to(self.device)

        # Read the rollout from the buffer, all (T, P, ...)
        tick        = self.buffer["tick"]
        map         = self.buffer["map"]
        team        = self.buffer["team"]
        adversary   = self.buffer["adversary"]
        action      = self.buffer["action"]
        selection   = self.buffer["selection"]
        target      = self.buffer["target"]
        position    = self.buffer["position"]
        log_probs   = self.buffer["log_prob"]
        values      = self.buffer["value"]
        next_values = np.concatenate([values[1:], last_value[None]]) # Shift value by one to get the next one, last one was computed
        rewards     = self.buffer["reward"]
        done        = self.buffer["done"]

        # metrics will be used to construct diagrams
        metrics = {
            "learning/policy loss"           : [],
            "learning/value loss"            : [],
            "learning/total entropy"         : [],
            "learning/action head entropy"   : [],
            "learning/selection head entropy": [],
            "learning/target head entropy"   : [],
            "learning/position head entropy" : [],
            "learning/approx kl"             : [],
            "learning/clip frac"             : []
            }

        # Delta is directly computed into A
        A = rewards + self.gamma * next_values * ~done - values
        for t in reversed(range(self.horizon - 1)):
            A[t] += self.gamma * self.lam * A[t + 1] * ~done[t]

        G = A + values

        # Make sequences
        tick          = seq(tick)
        map           = seq(map)
        team          = seq(team)
        adversary     = seq(adversary)
        action        = seq(action)
        selection     = seq(selection)
        target        = seq(target)
        position      = seq(position)
        h0, c0        = seq(self.buffer["h_0"])[:, 0], seq(self.buffer["c_0"])[:, 0]
        log_probs_old = seq(log_probs)
        A             = seq(A)
        G             = seq(G)
        done          = seq(done)

        V_old              = seq(values)
        explained_variance = (1 - (G - V_old).var() / G.var()).item()

        A = (A - A.mean()) / (A.std(correction=0) + 1e-8)

        # The buffer stores ability ids but the action head works on indices
        # So we get the indice from the action id
        action_index = (action[..., None] == self.actions_ids).long().argmax(-1)

        for _ in range(self.epochs):
            for i in torch.randperm(len(action), device=self.device).chunk(self.minibatches):

                # Replay each sequence through the LSTM, step by step
                h, c           = h0[i], c0[i]
                log_prob, V, S = [], [], []
                action_head_entropy, selection_head_entropy, target_head_entropy, position_head_entropy = [], [], [], [] 
                acts, attacks, moves = [], [], []

                for t in range(self.sequence_length):
                    observation = {"tick"     : tick[i, t],
                                   "map"      : map[i, t],
                                   "team"     : team[i, t],
                                   "adversary": adversary[i, t]}
                    
                    new_action_policy, new_selection_policy, new_target_policy, new_position_policy, *_, v, h, c = self(observation, h, c, action_index[i, t])
                    old_action, old_selection, old_targets, old_position = action_index[i, t], selection[i, t], target[i, t], position[i, t]

                    # Booleans to mask heads
                    act    = old_action > 0
                    acts.append(act)
                    move   = action[i, t] == 3794
                    moves.append(move)
                    attack = action[i, t] == 3674
                    attacks.append(attack)

                    # Self explanatory code, get the log_prob of past action under new policy, get entropy and new value
                    log_prob.append(new_action_policy.log_prob(old_action) + new_selection_policy.log_prob(old_selection).sum(-1) * act + new_position_policy.log_prob(old_position) * move + new_target_policy.log_prob(old_targets) * attack)

                    action_head_entropy.append(new_action_policy.entropy())
                    selection_head_entropy.append(new_selection_policy.entropy().sum(-1) * act)
                    target_head_entropy.append(new_target_policy.entropy() * attack)
                    position_head_entropy.append(new_position_policy.entropy() * move)

                    
                    S.append(action_head_entropy[-1] + selection_head_entropy[-1] + target_head_entropy[-1] + position_head_entropy[-1])
                    V.append(v)

                    # Wipe memory on new units
                    not_done = ~done[i, t, None]
                    h, c = h * not_done, c * not_done

                log_prob, V, S = torch.stack(log_prob, 1), torch.stack(V, 1), torch.stack(S, 1)

                # r_t(theta) doesnt work as variable names cannot have parenthesis
                # we call it rho
                log_rho = log_prob - log_probs_old[i]
                rho     = torch.exp(log_rho)
                L_clip  = torch.min(rho * A[i], rho.clamp(1 - self.epsilon_clip, 1 + self.epsilon_clip) * A[i]).mean()
                L_vf    = ((V - G[i]) ** 2).mean()
                S       = S.mean()
                loss    = -L_clip + self.c1 * L_vf - self.c2 * S

                self.optimizer.zero_grad() # Delete old gradient
                loss.backward()            # Compute new gradient, through the L steps
                torch.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
                self.optimizer.step()      # update the network

                with torch.no_grad():
                    metrics["learning/value loss"].append(L_vf.item())
                    metrics["learning/policy loss"].append(-L_clip.item())
                    metrics["learning/total entropy"].append(S.mean().item())
                    metrics["learning/action head entropy"].append(torch.stack(action_head_entropy).mean().item())
                    metrics["learning/selection head entropy"].append(torch.where(torch.stack(acts, 1), torch.stack(selection_head_entropy, 1), torch.nan).nanmean().item())
                    metrics["learning/target head entropy"].append(torch.where(torch.stack(attacks, 1), torch.stack(target_head_entropy, 1), torch.nan).nanmean().item())
                    metrics["learning/position head entropy"].append(torch.where(torch.stack(moves, 1), torch.stack(position_head_entropy, 1), torch.nan).nanmean().item())
                    metrics["learning/approx kl"].append(((rho - 1) - log_rho).mean().item())
                    metrics["learning/clip frac"].append(((rho - 1).abs() > self.epsilon_clip).float().mean().item())

        learning_rate = self.scheduler.get_last_lr()[0]
        self.scheduler.step()
        self.ptr = 0
        return {name: np.nanmean(scalar) for name, scalar in metrics.items()} | {
            "learning/learning rate"     : learning_rate,
            "learning/explained variance": explained_variance,
        }
