# S-star
S-star is [Maxence](https://github.com/Mxncrou)'s environment for development in the field of centralised training and execution (CTCE) and multi agent reinforcement learning (MARL) based on [Blizzard](https://www.blizzard.com)'s [Starcraft II](https://en.wikipedia.org/wiki/StarCraft_II:_Wings_of_Liberty) RTS Game. S-star use of [Starcraft II machine learning API](https://github.com/Blizzard/s2client-proto) and  [Burny's SC2](https://github.com/BurnySc2/python-sc2) to provide a convenient interface for agents to interact with StarCraft II, getting observations and performing actions.

## Quick start (Windows)
Download the Battle.net launcher on [Blizzard](https://www.blizzard.com)'s official page, create an account and launch starcraft II once. Make sure to have [Astral's](https://github.com/astral-sh) [uv](https://docs.astral.sh/uv/) package downloaded and run:

```bash
uv venv --python 3.12
uv sync
```

Then, run `maps_install.py` in `src/SC2` to install both map, though now only `BotMicroArena_6` works with our environment as of now.

## The scenarios
The environment focus on [SC2 AI arena](https://aiarena.net/)'s micro management maps:

| BotMicroArena_6 | PlateauMicro_2 |
|-----------------|-----------------|
| <img src="demo/maps/BotMicroArena_6_agent.png"> | <img src="demo/maps/PlateauMicro_2_agent.png"> |

>ps: the MARL part will be implemented later. The goal is to be able to play in the micro management ladder, where bot control every units every ticks of play. For now, I stick to every 8 ticks and a centralised network to test architecture, among other things.