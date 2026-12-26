# Two-heater experiment: data provenance and third-party notices

## Obtain the measurements

Run `python3 get_data.py` once from the example directory. Python's standard library retrieves the three records directly from their original repositories at the revisions listed below. Each file is checked against its byte count and SHA-256 before installation in `data/`. The script reuses verified files and refuses to overwrite a mismatched file. For a local integrity check with no network access, run `python3 get_data.py --check`.

For offline setup, save the raw downloads in the table to a separate directory using the local filenames shown. Run `python3 get_data.py --from-dir /path/to/downloads`. Preserve the original bytes, including each file's line endings. Spreadsheet applications and text-mode transfers can alter them.

| Local filename | Source record at the pinned revision | Samples | Bytes | Role |
| --- | --- | ---: | ---: | --- |
| train.csv | [APMonitor, energy balance](https://raw.githubusercontent.com/APMonitor/arduino/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression/Energy_balance_MIMO/Python_minimize/data.txt) | 599 | 104948 | Structure selection, calibration and the separate limited-excitation experiment |
| hold.csv | [APMonitor, second-order MIMO](https://raw.githubusercontent.com/APMonitor/arduino/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression/2nd_order_MIMO/GEKKO/data.txt) | 201 | 25186 | Independent replay and state estimation |
| transfer.csv | [Dowling Lab, TCLab step test](https://raw.githubusercontent.com/dowlinglab/pyomo-doe/d250c5b0625afb35007c075df1e0f7125e74017d/data/tclab_step_test.csv) | 901 | 26515 | Cross-laboratory transfer check |

The SHA-256 values below are for the original files in binary mode.

```text
10278caee2b095cca028e19acd9146157a75cdd8426e0490231de7a9def8ebdc  train.csv
60d009e96a592c3379cf2808cc06180ff517fd28b133eea9edf7038ce2d76b01  hold.csv
0c5fc5917a3693ca73a9240f0f40aea711fe1458853b88dd9c9db54fded776ec  transfer.csv
```

The code reads time in seconds, commands in percent and measured temperatures in degrees Celsius. The APMonitor training record also includes two set-point columns, which the analysis omits. The step-test loader reorders columns in memory. All experiment outputs are generated locally. Some output tables include measured temperatures and logged commands. Keep these tables out of source-only releases.

## Attribution and scope

- The [APMonitor Arduino Process Control Temperature Lab](https://github.com/APMonitor/arduino/tree/f36e65a70dd7122d1829883899e40e56bf6c4279) repository publishes an [Apache License 2.0](https://github.com/APMonitor/arduino/blob/f36e65a70dd7122d1829883899e40e56bf6c4279/LICENSE). A verbatim copy is in `data/APMONITOR-LICENSE.txt`.
- The [Dowling Lab Pyomo.DoE workshop](https://github.com/dowlinglab/pyomo-doe/tree/d250c5b0625afb35007c075df1e0f7125e74017d) repository publishes a [BSD 3-Clause License](https://github.com/dowlinglab/pyomo-doe/blob/d250c5b0625afb35007c075df1e0f7125e74017d/LICENSE), copyright (c) 2024, Alexander Dowling. A verbatim copy is in `data/NOTRE_DAME-LICENSE.txt`.
- These notices describe the licenses in the source repositories at the pinned revisions. Original data remain subject to their applicable terms. The example's code license does not relicense third-party records, publications or dependencies. The raw measurement files and the published board drawing are obtained separately.
- The component layout comes from Junho Park, R. Abraham Martin, Jeffrey D. Kelly and John D. Hedengren (2020), [Benchmark temperature microcontroller for process dynamics and control](https://doi.org/10.1016/j.compchemeng.2020.106736), *Computers & Chemical Engineering* **135**, 106736. See Fig. 2(a) on PDF page 5 of the [author manuscript](https://apm.byu.edu/prism/uploads/Members/2020_park_tclab.pdf). The example stores the inferred component labels and measured coordinates. Replaying them requires no PDF or external model. To repeat geometry detection, use your own copy of the full upright colour page.
- Dependencies are installed separately. NumPy, SciPy and Pillow support the default workflow. If using PyMuPDF to render a PDF, review [its AGPL and commercial licensing options](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright). Image input and cached geometry can be used without a PDF renderer.

The temperature traces are laboratory measurements. Command sweeps, feedback trajectories and simulated endpoint errors are model predictions. The example sends no commands to equipment.
