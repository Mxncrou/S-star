import asyncio
from collections import deque
from pathlib import Path

import numpy as np
import torch
from s2clientprotocol import raw_pb2 as r_pb
from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2.client import Client
from sc2.data import Race
from sc2.pixel_map import PixelMap
from sc2.player import Bot
from sc2.portconfig import Portconfig
from sc2.protocol import ProtocolError
from sc2.sc2process import SC2Process
from tensordict import TensorDict
from torchrl.data import Binary, Bounded, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase

from sc2 import maps

ACTIONS = [0, 3665, 3794, 3674]  # none, stop, move, attack


def reachable(pathing):
    # Keep real pathable region, sometimes the map editor make a region unreachable pathable
    # Placeholder code made by Claude Code.
    height, width = pathing.shape
    labels, sizes = np.zeros(pathing.shape, int), [0]

    for start in zip(*np.nonzero(pathing)):
        if labels[start]:
            continue

        sizes.append(0)
        label          = len(sizes) - 1
        labels[start]  = label
        queue          = deque([start])

        while queue:
            y, x = queue.popleft()
            sizes[label] += 1
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < height and 0 <= nx < width and pathing[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = label
                    queue.append((ny, nx))

    return (labels == np.argmax(sizes)).astype(pathing.dtype)


class SC2Env(EnvBase):
    # Handle a game of two ai (two client) for self play in one map
    # worst case for the scenario rn is 19 (16 zerglings + 2 roaches + 1 pylon)
    # Game length by micro management sc2 ai arena is always 2688 ticks
    # Maps are 52 * 72

    def __init__(self, n_units = 19, game_length=2688, map_height=56, map_width=72, device="cpu"):
        super().__init__(device=device, batch_size=torch.Size([2]))

        # Game's loop
        self.loop     = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # Scenario setting
        self.n_units     = n_units
        self.game_length = game_length

        # Specs, batch is for 2 players
        self.observation_spec = Composite(
            tick      = Bounded(low=0, high=game_length + 1, shape=(1,)),
            #                                             ^ + 1 from the return in _reset()
            map       = Bounded(low=0, high=1,               shape=(3, map_height, map_width)),
            team      = Unbounded(                           shape=(n_units, 11)),
            adversary = Unbounded(                           shape=(n_units, 11))
            ).expand(2)
        
        self.full_action_spec = Composite(
            action    = Categorical(len(ACTIONS)),
            selection = Binary(n_units),
            target    = Categorical(n_units),
            position  = Categorical(map_height * map_width)
            ).expand(2)
        
        self.reward_spec = Bounded(low=-10, high=10, shape=(1,)).expand(2, 1)
        
        self.full_done_spec   = Composite(
            done       = Categorical(2, shape=(1,), dtype=torch.bool),
            terminated = Categorical(2, shape=(1,), dtype=torch.bool),
            truncated  = Categorical(2, shape=(1,), dtype=torch.bool)
            ).expand(2)

    def launch(self):

        # Create the two game process and controllers
        self.process     = [SC2Process(resolution=(64, 48)), SC2Process(resolution=(64, 48))]
        self.controllers = self.loop.run_until_complete(asyncio.gather(*(p.__aenter__() for p in self.process)))

        # Ports
        self.portconfig = Portconfig()

        # The host creates the game: map, and two player slots
        players = [Bot(Race.Random, None), Bot(Race.Random, None)]
        self.loop.run_until_complete(self.controllers[0].create_game(maps.get("BotMicroArena_6"), players, realtime=False))

        # One client per process, both join the game
        self.clients    = [Client(c._ws) for c in self.controllers]
        joins           = (c.join_game(race=Race.Random, portconfig=self.portconfig) for c in self.clients)
        self.player_ids = self.loop.run_until_complete(asyncio.gather(*joins))

        # Below some info we get now because they won't change
        # The map itself
        game_info    = self.loop.run_until_complete(self.clients[0].get_game_info())
        self.pathing = reachable(game_info.pathing_grid.data_numpy) # [height, width], 1 where ground units can walk and get to
        self.height  = game_info.terrain_height.data_numpy        # [height, width], 0-255

    def _reset(self, tensordict=None):

        try:
            # Map I use have a trigger to kill every units once any player type 'reset'
            # It also handle unit spawn
            # We wait 16 ticks so everything spawn correctly
            self.loop.run_until_complete(self.clients[0].chat_send("reset", team_only=False))

            self.loop.run_until_complete(asyncio.gather(*(c.step(16) for c in self.clients)))
            answers = self.loop.run_until_complete(asyncio.gather(*(c.observation() for c in self.clients)))

            # Then we get ordered tags for player 1 and 2
            # This will help making a fixed table fo observations
            self.tags = {pid: sorted(u.tag for u in a.observation.observation.raw_data.units if u.owner == pid) for pid, a in zip(self.player_ids, answers)}
            self.tags = {pid: (t + [0] * self.n_units)[:self.n_units] for pid, t in self.tags.items()}

            # Get the starting tick, reset rewards and return the first observation
            self.start   = answers[0].observation.observation.game_loop
            self.rewards = {1: 0, 2: 0}
            self.phi     = {1: 0, 2: 0}
            self.army0   = None # Set on the first step

            return self._step(None, 1).exclude("reward")

        except ProtocolError:
            self.close()
            self.launch()
            return self._reset()

    def _step(self, actions, n=8):
        try:

            # Send orders
            # Each player gives an action index, selected units, target (row of enemy it target) and position (y * width + x)
            sends = []
            for client, pid in zip(self.clients, self.player_ids):

                # In case nothing, during reset()
                if actions is None:
                    continue

                action, selection, target, position = (actions[key][pid - 1].tolist() for key in ("action", "selection", "target", "position"))
                action = ACTIONS[action]
                tags   = [tag for tag, chosen in zip(self.tags[pid], selection) if chosen and tag]

                # Start to make the command
                cmd = r_pb.ActionRawUnitCommand(ability_id=action, unit_tags=tags)

                # Move needs a position, attack needs an enemy
                if action == 3794: # Move id
                    cmd.target_world_space_pos.x = position %  self.pathing.shape[1] + 0.5
                    cmd.target_world_space_pos.y = position // self.pathing.shape[1] + 0.5
                elif action == 3674: # Attack id
                    enemy_tag = self.tags[3 - pid][target]
                    cmd.target_unit_tag = enemy_tag

                # Build the request and the coroutine
                request = sc_pb.RequestAction(actions=[sc_pb.Action(action_raw=r_pb.ActionRaw(unit_command=cmd))])
                sends.append(client._execute(action=request))

            # Send the orders
            if sends:
                self.loop.run_until_complete(asyncio.gather(*sends))

            # Advance the game of n ticks after the orders, then collect the observation
            self.loop.run_until_complete(asyncio.gather(*(c.step(n) for c in self.clients)))
            answers = self.loop.run_until_complete(asyncio.gather(*(c.observation() for c in self.clients)))

            seen = {pid: answer.observation.observation for pid, answer in zip(self.player_ids, answers)}

        except ProtocolError:
            # Truncation not handled yet, a crash ends the episode like a real end
            self.close()
            self.launch()
            next_tensordict = self._reset()
            next_tensordict["reward"] = torch.zeros(2, 1, device=self.device)
            next_tensordict["done"].fill_(True)
            next_tensordict["truncated"].fill_(True)
            return next_tensordict

        # Rewards, potential.
        PYLON = 60    # id
        GAMMA = 0.997 # Must match the learner's gamma
        K     = 0.5   # Shaping weight

        # Each player's own units still alive, its pylon, and its army strength (health + shield)
        own    = {pid: [u for u in seen[pid].raw_data.units if u.tag in self.tags[pid]] for pid in (1, 2)}
        pylons = {pid: [u for u in own[pid] if u.unit_type == PYLON] for pid in (1, 2)}
        army   = {pid: sum(u.health + u.shield for u in own[pid] if u.unit_type != PYLON) for pid in (1, 2)}

        # Is the game done?
        done   = not pylons[1] or not pylons[2] or seen[1].game_loop - self.start >= self.game_length

        # Main reward, pylon damage taken plus 50 if destroyed
        lost   = {pid: 500 - sum(u.health + u.shield for u in pylons[pid]) + 50 * (not pylons[pid]) for pid in (1, 2)}

        # Army potential (normalised share of the army still alive)
        # (phi_1 = -phi_2) and 0 at the start of the episode
        if self.army0 is None:
            self.army0 = {pid: max(army[pid], 1) for pid in (1, 2)}
        phi = {pid: K * (army[pid] / self.army0[pid] - army[3 - pid] / self.army0[3 - pid]) for pid in (1, 2)}

        reward = []
        for pid in (1, 2):
            # Zero sum reward on pylon damage and destruction
            score = lost[3 - pid] - lost[pid]

            # Plus potential based shaping which is gamma * phi(s') - phi(s), with phi(terminal) = 0
            reward.append([(score - self.rewards[pid]) / 100 + GAMMA * phi[pid] * (not done) - self.phi[pid]])
            self.rewards[pid] = score
        self.phi = phi

        # Observations, one row per player
        row = lambda u: [u.unit_type, u.pos.x, u.pos.y, u.pos.z, u.facing, u.radius, u.health, u.health_max, u.shield, u.shield_max, u.weapon_cooldown]

        tick, map, team, adversary = [], [], [], []
        for pid in (1, 2):
            o     = seen[pid]
            units = {u.tag: u for u in o.raw_data.units}

            tick.append([o.game_loop - self.start])
            map.append(np.stack([self.pathing, self.height / 255, PixelMap(o.raw_data.map_state.visibility).data_numpy / 2]))
            #                                                                                                          ^ Default SC2 is 0, 1, 2 for unknown, visited, in vision. /2 normalise it 0-1.
            team.append([row(units[t]) if t in units else [0] * 11 for t in self.tags[pid]])
            adversary.append([row(units[t]) if t in units else [0] * 11 for t in self.tags[3 - pid]])

        as_tensor = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)
        return TensorDict({
            "tick"      : as_tensor(tick),
            "map"       : as_tensor(map),
            "team"      : as_tensor(team),
            "adversary" : as_tensor(adversary),
            "reward"    : as_tensor(reward),
            "done"      : as_tensor([[done]] * 2, torch.bool),
            "terminated": as_tensor([[done]] * 2, torch.bool), # Truncation not handled yet
            "truncated" : as_tensor([[False]] * 2, torch.bool)
        }, batch_size=self.batch_size, device=self.device)

    def close(self, **kwargs):
        if hasattr(self, "process"):
            self.loop.run_until_complete(asyncio.gather(*(p.__aexit__() for p in self.process)))
            self.portconfig.clean()
            del self.process

    # Needed for torchrl
    # seed is managed by SC2 itself
    def _set_seed(self, seed):
        pass

    def save_replay(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.loop.run_until_complete(self.clients[0].save_replay(path))