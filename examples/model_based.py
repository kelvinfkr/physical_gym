"""Model-based RL: SHAC learns inside the twin by differentiating through its physics. Zero plant steps."""
import physical_gym_gallery as pgg

ENV = "toy-tank-v1"
print("the twin is wrong about:", *pgg.mismatch(ENV).items(), sep="\n  ")
policy, log = pgg.learn(ENV, algo="shac", steps=1_000_000, seed=0)

for name, pi in {**pgg.baselines(ENV), "shac": policy}.items():
    s = pgg.evaluate(ENV, pi, seed=1000, episodes=256)
    print(f"{name:9s} return {s['return_mean']:7.2f}   worst 5% {s['worst_5pct']:7.2f}   violations {s['violation_rate']}")
print(f"plant steps {log['plant_steps']}, twin steps {log['twin_steps']}, {log['wall_time_s']:.0f} s")
