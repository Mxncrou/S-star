from src.SC2.environment import SC2Env


def main():

    env = SC2Env(realtime=True)

    try:
        env.launch()
        env.reset()

        for _ in range(5):
            _, _, done = env.step([[], []])
            if done:
                env.reset()
        
    finally:
        env.close()


if __name__ == "__main__":
    main()