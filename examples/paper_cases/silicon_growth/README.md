# Silicon growth · paired trajectory replay

Run `python3 replay.py` with Python 3.9 or newer. One simulated Czochralski growth run used fixed settings. The paired run adjusted pulling speed, heater power and crucible lift under feedback. The same seed was used in both. The first 60 one-minute samples of crystal diameter (mm) are in [silicon.csv](silicon.csv), drawn from the Physical Gym Gallery silicon example, snapshot 3468e961, series hold_setpoints and adc_rule. This example replays the recorded trajectories. It does not simulate new growth conditions.

| Setting | Absolute error at 60 min | Samples outside 306 ± 3 mm |
|---|---:|---:|
| Fixed | 18.61 mm | 39 / 60 |
| Feedback | 1.77 mm | 27 / 60 |

A final diameter within tolerance does not guarantee uniformity throughout the growth period. Neither metric establishes crystal quality.

![Crystal diameter over time with a schematic view of the processed wafer](../figures/silicon.jpg)
