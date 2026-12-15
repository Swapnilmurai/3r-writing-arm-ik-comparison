#!/bin/bash
# Compile ROBOT_stepper_runner.ino against the mock Arduino API for every exported method and run 4 scenarios.
# usage: bash arduino_src/host_test/run_host_tests.sh   (from the project root)
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HT="$ROOT/arduino_src/host_test"; OUTD="$ROOT/results/phase_cd/arduino/host_test"
mkdir -p "$OUTD"
for m in Analytic NullSpace ANN ANN_FABRIK; do
  B="$HT/build/$m"; mkdir -p "$B"
  g++ -O2 -std=c++17 -Wall -Wextra -I"$HT" -I"$ROOT/results/phase_cd/arduino/$m/ROBOT_stepper_runner" -I"$ROOT/arduino_src/ROBOT_stepper_runner" "$HT/host_test.cpp" -o "$B/host_test"
  for mode in run run_back bad_counter; do
    "$B/host_test" "$OUTD/${m}_${mode}_events.csv" $mode > "$OUTD/${m}_${mode}_stdout.txt"
  done
  "$B/host_test" "$OUTD/${m}_estop_events.csv" estop 30000000 > "$OUTD/${m}_estop_stdout.txt"   # E-stop interrupt at 30 s of mock time
done
echo "host tests executed"
