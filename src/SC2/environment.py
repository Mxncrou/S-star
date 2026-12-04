import asyncio
from collections import deque
from pathlib import Path

import numpy as np
from s2clientprotocol import raw_pb2 as r_pb
from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2.client import Client
from sc2.data import Race
from sc2.pixel_map import PixelMap
from sc2.player import Bot
from sc2.portconfig import Portconfig
from sc2.protocol import ProtocolError
from sc2.sc2process import SC2Process

from sc2 import maps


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


class SC2Env:
    # Handle a game of two ai (two client) for self play in one map

    def __init__(self, n_units = 19, game_length=2688):

        # Game's loop
        self.loop     = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # Scenario setting
        self.n_units     = n_units     # worst case for the scenario rn is 19 (16 zerglings + 2 roaches + 1 pylon)
        self.game_length = game_length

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

    def reset(self):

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

            return self.step([[], []], 1)[0]

        except ProtocolError:
            self.close()
            self.launch()
            return self.reset()

    def step(self, actions, n=8):
        try:

            # Send orders
            # Each player gives an action if, selected units, target (row of enemy it target) and position (y * width + x)
            sends = []
            for client, pid in zip(self.clients, self.player_ids):
                
                # In case nothing, during reset()
                if not len(actions[pid - 1]):
                    continue

                action, selection, target, position = actions[pid - 1]
                tags = [tag for tag, chosen in zip(self.tags[pid], selection) if chosen and tag]

                # Start to make the command
                cmd = r_pb.ActionRawUnitCommand(ability_id=action, unit_tags=tags)

                # Move needs a position, attack needs an enemy
                if action == 3794: # Move id
                    cmd.target_world_space_pos.x = position %  self.pathing.shape[1] + 0.5
                    cmd.target_world_space_pos.y = position // self.pathing.shape[1] + 0.5
                elif action == 3674: # Attack id
                    enemy_tag = self.tags[3 - pid][int(target)]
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
            self.close()
            self.launch()
            return self.reset(), (0,0), True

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
            reward.append((score - self.rewards[pid]) / 100 + GAMMA * phi[pid] * (not done) - self.phi[pid])
            self.rewards[pid] = score
        self.phi = phi

        # Observations
        row = lambda u: [u.unit_type, u.pos.x, u.pos.y, u.pos.z, u.facing, u.radius, u.health, u.health_max, u.shield, u.shield_max, u.weapon_cooldown]
        
        obs = {}
        for pid in (1, 2):
            o     = seen[pid]
            units = {u.tag: u for u in o.raw_data.units}                        # everything this player sees
            obs[pid] = {
                "tick"             : [o.game_loop - self.start],
                "map"              : np.stack([self.pathing, self.height / 255, PixelMap(o.raw_data.map_state.visibility).data_numpy / 2]).astype(np.float32),
                "team"             : np.array([row(units[t]) if t in units else [0] * 11 for t in self.tags[pid]],     np.float32),
                "adversary"        : np.array([row(units[t]) if t in units else [0] * 11 for t in self.tags[3 - pid]], np.float32),
            }

        return obs, tuple(reward), done

    def close(self):
        self.loop.run_until_complete(asyncio.gather(*(p.__aexit__() for p in self.process)))
        self.portconfig.clean()

    def save_replay(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.loop.run_until_complete(self.clients[0].save_replay(path))