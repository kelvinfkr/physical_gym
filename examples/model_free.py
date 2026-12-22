"""Model-free RL: PPO learns from the plant itself. The twin is never used."""
import physical_gym_gallery as pgg

ENV = "toy-tank-v1"
policy, log = pgg.learn(ENV, algo="ppo", steps=500_000, seed=0)

for name, pi in {**pgg.baselines(ENV), "ppo": policy}.items():
    s = pgg.evaluate(ENV, pi, seed=1000, episodes=256)
    print(f"{name:9s} return {s['return_mean']:7.2f}   worst 5% {s['worst_5pct']:7.2f}   violations {s['violation_rate']}")
print(f"plant steps {log['plant_steps']}, twin steps {log['twin_steps']}, {log['wall_time_s']:.0f} s")
