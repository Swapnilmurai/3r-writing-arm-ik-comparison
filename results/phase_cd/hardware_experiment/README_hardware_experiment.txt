HARDWARE EXPERIMENT PREPARATION (no physical experiment has been performed)
===========================================================================
1. Calibrate: fill Parameters_to_measure (or parameters_to_measure.csv). Update robot_config.yaml (stepper / stepper_sim) with the
   MEASURED values and re-run `python -m phase_cd.run_phase_d` and `python -m phase_cd.arduino_export` BEFORE the drawing runs, so that
   the command tables and the predictions in the grey columns match the calibrated arm.
2. Run one command file per candidate method (see Run_log); start with TIME_SCALE >= 3 and the pen lifted, then lower it.
3. Record every run in Run_log, including E-stops and timing faults. Failed runs are data.
4. Measure the checkpoints on the drawn trace; enter MEASURED_x_mm / MEASURED_y_mm in the ROBOT frame.
5. Either read the green summary cells in the workbook, or fill the CSV and run
   `python -m phase_cd.compare_measured results/phase_cd/hardware_experiment/sim_vs_measured_<method>.csv`.
Simulated agreement with a measurement would be evidence about the model; it would not by itself validate the method.
