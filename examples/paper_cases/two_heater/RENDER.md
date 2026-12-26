# Dual-heater board rendering

Run these commands in the directory containing `board.py`. The reference images use Blender 3.3.21 LTS and Cycles on the CPU. The script builds the complete scene from primitives and uses the built-in font. No external model, texture or hardware is needed.

```sh
blender -b --factory-startup -P board.py -- board.png 2400 16
blender -b --factory-startup -P board.py -- board_20s.png 2400 16 20
blender -b --factory-startup -P board.py -- board_60s.png 2400 16 60
```

The arguments after `--` give the output filename, width in pixels, samples per pixel and an optional time in seconds. Omit the time to render the board without a temperature overlay. The three commands produce transparent 2400 × 1843 PNGs. Use 880 pixels and four samples for a quick preview. Denoising and small shading details may vary with the Blender build.

## Layout evidence

The upright layout in Park et al. (2020), Fig. 2(a), supplies the component positions. The case stores pad centres in [features.json](features.json) and the component interpretation in [hypothesis.json](hypothesis.json). A nominal header pitch of 2.54 mm and the average of the two measured pitches give a scale of about 0.201 mm per pixel. The heater centres are 15.28 mm apart. Each sensor centre lies 5.13 mm below its paired heater in the upright view. Q2 and T2 form the pair on the left. Q1 and T1 form the pair on the right. The header rows contain 18 and 14 positions.

The layout reader assumes this upright board and uses component descriptions from the source. These assignments do not establish the driver law, the powers, the thermal coupling or the sensor response time. Package heights, lead shapes, corner geometry, auxiliary parts and copper traces are illustrative. The image is unsuitable as a wiring diagram or fabrication drawing.

## Temperature overlays

The coloured packages show four lumped temperatures in the simulated linear-response case of [feedback40.py](feedback40.py). Heater 1 stays at 5%. Heater 2 starts at 80%. The policy uses one reading of sensor 2 at 20 s and selects 100% for the remaining 40 s in this case. The target is the **sensor 2** reading at 60 s. The heater itself can be warmer.

| Time | Q1 heater | Q2 heater | T1 sensor | T2 sensor |
|---|---:|---:|---:|---:|
| 20 s | 40.576 °C | 37.301 °C | 42.069 °C | 36.322 °C |
| 60 s | 37.483 °C | 41.189 °C | 38.583 °C | 39.862 °C |

Each coloured package uses one value on the same cool-to-warm scale from 36 to 43 °C. The surfaces are shaded by studio lights. Use the table for numerical readings. No continuous temperature field was inferred. Both snapshots come from simulation, with parameters fitted to recorded data.

## Check the source values

After installing the case requirements, run the check with ordinary Python.

```sh
python3 verify_board.py
```

The check derives separations from the extracted coordinates and compares them with [reference/model.json](reference/model.json) and the rendering script. It then integrates the four states from [reference/power_laws.json](reference/power_laws.json) at one-second intervals using the commands in [reference/feedback40_trajectories.csv](reference/feedback40_trajectories.csv). It verifies every T2 reading and all eight displayed temperatures in the script to within 1e-9 °C. This is a numerical consistency check. The precision does not describe sensor accuracy.
