import asyncio

import numpy as np
import yaml
from s2clientprotocol import query_pb2 as q_pb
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


class SC2Env:
    # Handle a game of two ai (two client) for self play
    def __init__(self, realtime = False, n_units = 19, game_length=2688, seed=None):

        # Game's loop
        self.realtime = realtime
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # Scenario setting
        self.n_units     = n_units # worst case for the scenario rn is 19 (16 zerglings + 2 roaches + 1 pylon)
        self.game_length = game_length

        # For the random units sampling
        self.rng     = np.random.default_rng(seed)

        # Table with available abilities per unit id
        # Action slots of each unit type: {unit_type: [8 ability ids or None]}
        with open("src/SC2/action_space.yaml") as f:
            self.space = yaml.safe_load(f)

    def launch(self):

        # Create the two game process and controllers
        self.process     = [SC2Process(), SC2Process()]
        self.controllers = self.loop.run_until_complete(asyncio.gather(*(p.__aenter__() for p in self.process)))

        # Ports
        self.portconfig = Portconfig()

        # The host creates the game: map, and two player slots
        players = [Bot(Race.Random, None), Bot(Race.Random, None)]
        self.loop.run_until_complete(self.controllers[0].create_game(maps.get("BotMicroArena_6"), players, realtime=self.realtime))

        # One client per process, both join the game
        self.clients    = [Client(c._ws) for c in self.controllers]
        joins           = (c.join_game(race=Race.Random, portconfig=self.portconfig) for c in self.clients)
        self.player_ids = self.loop.run_until_complete(asyncio.gather(*joins))

        # Below some info we get now because they won't change
        # The map itself
        game_info = self.loop.run_until_complete(self.clients[0].get_game_info())
        self.pathing = game_info.pathing_grid.data_numpy          # [height, width], 1 where ground units can walk
        self.height  = game_info.terrain_height.data_numpy        # [height, width], 0-255

        # The units ids to spawn with names, remap  to remap specific abilities to general abilities 
        game_data      = self.loop.run_until_complete(self.clients[0].get_game_data())
        self.units_ids = {u.name: type_id for type_id, u in game_data.units.items()}
        self.remap     = {a.exact_id.value: a.id.value for a in game_data.abilities.values()}

    def reset(self):

        try:
            # Map I use have a trigger to kill every units once any player type 'reset'
            # It also handle unit spawn
            # We wait 16 ticks so everything spawn correctly
            self.loop.run_until_complete(self.clients[0].chat_send("reset", team_only=False))

            if not self.realtime:
                self.loop.run_until_complete(asyncio.gather(*(c.step(16) for c in self.clients)))
                answers = self.loop.run_until_complete(asyncio.gather(*(c.observation() for c in self.clients)))
            else:
                now     = self.loop.run_until_complete(self.clients[0].observation()).observation.observation.game_loop
                answers = self.loop.run_until_complete(asyncio.gather(*(c.observation(now + 16) for c in self.clients)))

            # Then we get ordered tags for player 1 and 2
            # This will help making a fixed table fo observations
            self.tags = {pid: sorted(u.tag for u in a.observation.observation.raw_data.units if u.owner == pid)
                        for pid, a in zip(self.player_ids, answers)}
            self.tags = {pid: (t + [0] * self.n_units)[:self.n_units] for pid, t in self.tags.items()}

            # Get the starting tick, reset rewards and return the first observation
            self.start   = answers[0].observation.observation.game_loop
            self.rewards = {1: 0, 2: 0}
            return self.step([[], []], 1)[0]

        except ProtocolError:
            self.close()
            self.launch()
            return self.reset()

    def step(self, actions, n=16):
        try:

            # Send orders
            # Each player return a list of key (ability id), kind (what the ability needs, to mask), a either the target or x depending on kind, b is y, *picks (allies units to select and execute the order for)
            sends = []
            for client, pid in zip(self.clients, self.player_ids):
                
                # In case nothing, during reset()
                if not len(actions[pid - 1]):
                    continue

                aid, kind, a, b, *picks = (int(value) for value in actions[pid - 1])
                tags = [self.tags[pid][i] for i in picks if i < self.n_units and self.tags[pid][i]] # For picks, associate the pick row number to it's tag thanks to the ordered list

                # In case nothing, again. You never know.
                if not (aid and tags):
                    continue

                # Start to make the command
                cmd = r_pb.ActionRawUnitCommand(ability_id=aid, unit_tags=tags)

                # Check kind, and either use a as a target, or a and b as x and y. Or pass.
                if kind == 1:
                    target = (self.tags[pid] + self.tags[3 - pid])[a]
                    if not target:
                        continue
                    cmd.target_unit_tag = target
                elif kind == 2: cmd.target_world_space_pos.x, cmd.target_world_space_pos.y = a + 0.5, b + 0.5

                # Build the request and the coroutine
                request = sc_pb.RequestAction(actions=[sc_pb.Action(action_raw=r_pb.ActionRaw(unit_command=cmd))])
                sends.append(client._execute(action=request))

            # Send the orders
            if sends:
                self.loop.run_until_complete(asyncio.gather(*sends))

            # Advance the game of n ticks after the orders, then collect the observation
            if not self.realtime:
                self.loop.run_until_complete(asyncio.gather(*(c.step(n) for c in self.clients)))
                answers = self.loop.run_until_complete(asyncio.gather(*(c.observation() for c in self.clients)))
            else:
                now     = self.loop.run_until_complete(self.clients[0].observation()).observation.observation.game_loop
                answers = self.loop.run_until_complete(asyncio.gather(*(c.observation(now + n) for c in self.clients)))

            answers = self.loop.run_until_complete(asyncio.gather(*(c.observation() for c in self.clients)))
            seen    = {pid: answer.observation.observation for pid, answer in zip(self.player_ids, answers)}

            # Available actions
            queries = [c._execute(query=q_pb.RequestQuery(abilities=[q_pb.RequestQueryAvailableAbilities(unit_tag=t) for t in self.tags[pid] if t])) for c, pid in zip(self.clients, self.player_ids)]
            replies   = self.loop.run_until_complete(asyncio.gather(*queries))
            available = {}

            for pid, reply in zip(self.player_ids, replies):
                avail = np.zeros((self.n_units, 8), np.int64)
                
                for i, r in enumerate(reply.query.abilities[:self.n_units]):
                    can      = {x.ability_id for x in r.abilities} | {self.remap.get(x.ability_id, x.ability_id) for x in r.abilities}
                    slots    = self.space.get(r.unit_type_id, [None] * 8)
                    avail[i] = [s if s is not None and s in can else 0 for s in slots]
                
                available[pid] = avail

        except ProtocolError:
            self.close()
            self.launch()
            return self.reset(), (0,0), True

        # Rewards:  damage inflicted + 10 * enemies death - 0.5 * (damage received + allies death)
        hp    = {pid: sum(u.health + u.shield for u in seen[pid].raw_data.units if u.tag in self.tags[pid]) for pid in (1, 2)}
        alive = {pid: sum(u.tag in self.tags[pid] for u in seen[pid].raw_data.units) for pid in (1, 2)}

        reward = []
        for pid in (1, 2):
            e     = 3 - pid
            score = -hp[e] + 10 * (self.n_units - alive[e]) - 0.5 * (-hp[pid] + 10 * (self.n_units - alive[pid]))
            reward.append((score - self.rewards[pid]) / 100)
            self.rewards[pid] = score

        # Observations
        row = lambda u: [u.unit_type, u.pos.x, u.pos.y, u.pos.z, u.facing, u.radius, u.health, u.health_max, u.shield, u.shield_max, u.energy, u.energy_max, u.weapon_cooldown]
        
        obs = {}
        for pid in (1, 2):
            o     = seen[pid]
            units = {u.tag: u for u in o.raw_data.units}                        # everything this player sees
            obs[pid] = {
                "tick"             : o.game_loop - self.start,
                "map"              : np.stack([self.pathing, self.height / 255, PixelMap(o.raw_data.map_state.visibility).data_numpy / 2]).astype(np.float32),
                "team"             : np.array([row(units[t]) if t in units else [0] * 13 for t in self.tags[pid]],     np.float32),
                "adversary"        : np.array([row(units[t]) if t in units else [0] * 13 for t in self.tags[3 - pid]], np.float32),
                "available_actions": available[pid],
            }

        PYLON  = 60
        units  = {pid: [u for u in seen[pid].raw_data.units if u.tag in self.tags[pid]] for pid in (1, 2)}
        lost   = {pid: not any(u.unit_type == PYLON for u in units[pid]) or all(u.unit_type == PYLON for u in units[pid]) for pid in (1, 2)}
        done   = lost[1] or lost[2] or seen[1].game_loop - self.start >= self.game_length
        return obs, tuple(reward), done

    def close(self):
        self.loop.run_until_complete(asyncio.gather(*(p.__aexit__() for p in self.process)))
        self.portconfig.clean()