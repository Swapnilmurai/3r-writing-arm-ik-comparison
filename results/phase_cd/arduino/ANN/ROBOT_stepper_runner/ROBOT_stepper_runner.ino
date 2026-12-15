/*
  ROBOT_stepper_runner.ino  --  executes a pre-computed half-step command table on an Arduino Mega 2560
  driving three 28BYJ-48 stepper motors through ULN2003 driver boards (open loop, no feedback).

  STATUS: generated from a COMPUTATIONAL / SIMULATED study. This sketch has NOT been run on the physical robot
  (it has only been compiled and exercised on a host PC against a mock of the Arduino API, see host_test/).
  Treat the first run as an experiment: start with TIME_SCALE >= 3, keep a hand on the E-stop, and check the
  direction of every joint with the jog commands before running the table.

  Data: arduino_ROBOT_commands.h (generated, do not edit) holds, for every interval k = 1..N-1 of the Phase B time
  grid, the duration DT_US[k-1] and the signed half-step counts of the three motors executed in that interval.
  Positive count = positive motor command = CLOCKWISE joint rotation seen from above (robot_config.yaml convention).
  Step m of n of a motor in an interval is issued at   interval_start + (2m - 1) / (2n) * interval_duration,
  exactly the 'centred' spacing used by the simulation. One coil update is executed per loop pass (never two
  motors in the same pass), the earliest due step first, so motors are never stepped "simultaneously".

  Serial (115200 baud) commands, send one character:
     G   run the table from the home pose (refused unless the step counters are 0)
     R   run the table BACKWARDS (retrace to home, same timing; redraws the same line, no new ink)
     X   emergency stop (also: E-stop button on pin 2 to GND, external interrupt INT4): coils are released
     Z   declare "the arm is in the home pose NOW" (sets the step counters to 0)
     S   print status (counters, counters expected at the end of the table)
     1+ 1- 2+ 2- 3+ 3-   jog motor 1/2/3 by JOG_STEPS half-steps in the + / - direction (use this to confirm that '+'
                         turns the joint CLOCKWISE; if not, flip DIR_SIGN for that motor and re-check)
*/
#ifdef ROBOT_HOST_TEST
#include "Arduino.h"
#else
#include <Arduino.h>
#include <avr/pgmspace.h>
#endif
#include "arduino_ROBOT_commands.h"

// ============================ USER CONFIGURATION (edit here, not in the table) ============================
const uint8_t MOTOR_PINS[3][4] = { {22, 23, 24, 25},      // motor 1 -> ULN2003 IN1..IN4
                                   {26, 27, 28, 29},      // motor 2
                                   {30, 31, 32, 33} };    // motor 3
const uint8_t PIN_ESTOP = 2;                              // normally-open button to GND (INPUT_PULLUP), INT4 on the Mega
const uint8_t PIN_START = 3;                              // optional start button to GND (same as serial 'G')
const int8_t  DIR_SIGN[3] = { 1, 1, 1 };                  // wiring/mounting correction: -1 reverses the coil sequence of that motor
const float   TIME_SCALE = 1.0;                           // SPEED: 1.0 = planned timing, 3.0 = three times slower (all intervals stretched)
const float   SOFT_START_FACTOR = 1.0;                    // ACCELERATION: first SOFT_START_S seconds of table time are stretched by this factor
const float   SOFT_START_S = 0.0;                         //   (ramping down to 1.0 linearly); 0 = off. The planned profile already starts at rest.
const uint32_t MIN_STEP_PERIOD_US = 2929;                 // ASSUMED fastest allowed step rate per motor (341 Hz); calibrate on the arm
const float   MAX_STEP_ACCEL_HZ_S = 1500.0;               // ASSUMED; only used for the pre-flight warning count
const uint32_t LATE_ABORT_US = 20000;                     // a step issued more than this late aborts the run (timing fault)
const uint16_t JOG_STEPS = 64;                            // jog size (64 half-steps = 5.6 deg of OUTPUT shaft)
const uint16_t JOG_PERIOD_MS = 4;
const bool    HOLD_COILS_AFTER_RUN = false;               // false: release coils after the run (28BYJ-48 heats up when held)
const unsigned long STATUS_PERIOD_MS = 1000;
// ===========================================================================================================

static const uint8_t HALF_STEP[8] = { 0b0001, 0b0011, 0b0010, 0b0110, 0b0100, 0b1100, 0b1000, 0b1001 };   // bit0 = IN1 ... bit3 = IN4
static uint8_t phaseIdx[3] = { 0, 0, 0 };
static int32_t cum[3] = { 0, 0, 0 };                      // cumulative half-steps from home (positive = clockwise)
volatile bool g_estop = false;
static bool g_halted = false;
static uint32_t g_maxLate = 0, g_lateCount = 0;

void onEstop() { g_estop = true; }

inline void applyPattern(uint8_t j, uint8_t pat) {
  for (uint8_t b = 0; b < 4; b++) digitalWrite(MOTOR_PINS[j][b], (pat >> b) & 1);
#ifdef ROBOT_HOST_TEST
  mock_pattern_hook(j, pat);
#endif
}

inline void stepMotor(uint8_t j, int8_t dirCount) {       // dirCount = +1 / -1 in step-count space
  cum[j] += dirCount;
  phaseIdx[j] = (uint8_t)((phaseIdx[j] + 8 + dirCount * DIR_SIGN[j]) & 7);
  applyPattern(j, HALF_STEP[phaseIdx[j]]);
}

void releaseCoils() { for (uint8_t j = 0; j < 3; j++) applyPattern(j, 0); }

static inline uint32_t fnvByte(uint32_t h, uint8_t b) { return (h ^ b) * 16777619UL; }

static inline uint32_t tableDt(uint16_t k) { return pgm_read_dword(&ROBOT_DT_US[k]); }
static inline int8_t tableSteps(uint16_t k, uint8_t j) { return (int8_t)pgm_read_byte(&ROBOT_STEPS[k][j]); }

bool serialStopRequested() {
  while (Serial.available()) { char c = Serial.read(); if (c == 'X' || c == 'x') return true; }
  return false;
}

void haltEstop(uint16_t k, const __FlashStringHelper* why) {
  releaseCoils(); g_halted = true;
  Serial.print(F("ESTOP (")); Serial.print(why); Serial.print(F(") at interval ")); Serial.print(k);
  Serial.print(F(", counters ")); Serial.print(cum[0]); Serial.print(','); Serial.print(cum[1]); Serial.print(','); Serial.println(cum[2]);
  Serial.println(F("Coils released. Re-home the arm by hand, send Z, or reset the board."));
}

// pre-flight: integrity (FNV-1a), counters, step-rate guard, acceleration warnings
bool preflight(bool backwards) {
  uint32_t h = 2166136261UL; int32_t sum[3] = { 0, 0, 0 };
  uint16_t tooFast = 0, accWarn = 0; float prevRate = 0;
  for (uint16_t k = 0; k < ROBOT_NUM_INTERVALS; k++) {
    uint32_t dt = tableDt(k);
    for (uint8_t b = 0; b < 4; b++) h = fnvByte(h, (uint8_t)(dt >> (8 * b)));
    uint8_t nmax = 0;
    for (uint8_t j = 0; j < 3; j++) {
      int8_t s = tableSteps(k, j); h = fnvByte(h, (uint8_t)s); sum[j] += s;
      uint8_t a = (uint8_t)(s < 0 ? -s : s); if (a > nmax) nmax = a;
    }
    if ((uint32_t)nmax * MIN_STEP_PERIOD_US > (uint32_t)(dt * TIME_SCALE)) tooFast++;
    float rate = (float)nmax / (dt * TIME_SCALE * 1e-6f);
    if (k > 0 && fabs(rate - prevRate) / (dt * TIME_SCALE * 1e-6f) > MAX_STEP_ACCEL_HZ_S) accWarn++;
    prevRate = rate;
  }
  bool okSum = (h == ROBOT_TABLE_FNV1A) && sum[0] == ROBOT_FINAL_CUM[0] && sum[1] == ROBOT_FINAL_CUM[1] && sum[2] == ROBOT_FINAL_CUM[2];
  Serial.print(F("preflight: table ")); Serial.print(okSum ? F("OK") : F("CORRUPT"));
  Serial.print(F(", intervals ")); Serial.print(ROBOT_NUM_INTERVALS);
  Serial.print(F(", intervals above step-rate limit ")); Serial.print(tooFast);
  Serial.print(F(", step-acceleration warnings ")); Serial.println(accWarn);
  if (!okSum || tooFast) return false;
  bool atStart = backwards ? (cum[0] == ROBOT_FINAL_CUM[0] && cum[1] == ROBOT_FINAL_CUM[1] && cum[2] == ROBOT_FINAL_CUM[2])
                           : (cum[0] == 0 && cum[1] == 0 && cum[2] == 0);
  if (!atStart) { Serial.println(backwards ? F("refused: counters are not at the END of the table") : F("refused: counters are not 0 (send Z in the home pose)")); return false; }
  return true;
}

static inline uint32_t scaledDt(uint16_t k, uint32_t startUs) {
  float f = TIME_SCALE;
  if (SOFT_START_S > 0.0f && SOFT_START_FACTOR > 1.0f) {
    float x = 1.0f - (float)startUs / (SOFT_START_S * 1e6f / TIME_SCALE);
    if (x > 0) f *= 1.0f + (SOFT_START_FACTOR - 1.0f) * x;
  }
  return (uint32_t)(tableDt(k) * f + 0.5f);
}

// run the table (forwards, or backwards = retrace to home); returns true if it completed
bool runTable(bool backwards) {
  if (!preflight(backwards)) return false;
  g_maxLate = 0; g_lateCount = 0; g_halted = false; g_estop = false;
  Serial.println(backwards ? F("running table BACKWARDS (retrace to home)") : F("running table"));
  uint32_t t0 = micros(), start = 0; unsigned long lastStatus = millis();
  for (uint16_t i = 0; i < ROBOT_NUM_INTERVALS; i++) {
    uint16_t k = backwards ? (ROBOT_NUM_INTERVALS - 1 - i) : i;
    uint32_t dt = scaledDt(k, start), end = start + dt;
    uint8_t n[3], done[3] = { 0, 0, 0 }; int8_t dir[3]; uint32_t due[3];
    for (uint8_t j = 0; j < 3; j++) {
      int8_t s = tableSteps(k, j); if (backwards) s = -s;
      n[j] = (uint8_t)(s < 0 ? -s : s); dir[j] = (s < 0) ? -1 : 1;
      due[j] = n[j] ? start + (uint32_t)(1) * dt / (2UL * n[j]) : 0;           // step 1 of n: (2*1-1)/(2n) * dt
    }
    for (;;) {
      uint32_t el = micros() - t0;
      if (g_estop || digitalRead(PIN_ESTOP) == LOW) { haltEstop(i, F("button")); return false; }
      if (serialStopRequested()) { haltEstop(i, F("serial X")); return false; }
      int8_t pick = -1; uint32_t pickDue = 0;
      for (uint8_t j = 0; j < 3; j++)
        if (done[j] < n[j] && el >= due[j] && (pick < 0 || due[j] < pickDue)) { pick = j; pickDue = due[j]; }
      if (pick >= 0) {                                                          // exactly ONE coil update per pass
        uint32_t late = el - pickDue;
        if (late > g_maxLate) g_maxLate = late;
        if (late > 2000) g_lateCount++;
        if (late > LATE_ABORT_US) { releaseCoils(); g_halted = true; Serial.print(F("TIMING FAULT at interval ")); Serial.println(i); return false; }
        stepMotor(pick, dir[pick]);
        done[pick]++;
        if (done[pick] < n[pick]) due[pick] = start + (uint32_t)(2UL * done[pick] + 1) * dt / (2UL * n[pick]);
        continue;
      }
      if (el >= end) break;
    }
    start = end;
    if (millis() - lastStatus >= STATUS_PERIOD_MS) {
      lastStatus = millis();
      Serial.print(F("t=")); Serial.print(start / 1000000.0f, 1); Serial.print(F("s interval ")); Serial.print(i);
      Serial.print(F("/")); Serial.print(ROBOT_NUM_INTERVALS); Serial.print(F(" counters "));
      Serial.print(cum[0]); Serial.print(','); Serial.print(cum[1]); Serial.print(','); Serial.println(cum[2]);
    }
  }
  if (!HOLD_COILS_AFTER_RUN) releaseCoils();
  Serial.print(F("DONE counters ")); Serial.print(cum[0]); Serial.print(','); Serial.print(cum[1]); Serial.print(','); Serial.print(cum[2]);
  Serial.print(F(" (expected ")); 
  if (backwards) Serial.print(F("0,0,0")); else { Serial.print(ROBOT_FINAL_CUM[0]); Serial.print(','); Serial.print(ROBOT_FINAL_CUM[1]); Serial.print(','); Serial.print(ROBOT_FINAL_CUM[2]); }
  Serial.print(F("), max lateness us ")); Serial.print(g_maxLate); Serial.print(F(", steps later than 2 ms ")); Serial.println(g_lateCount);
  return true;
}

void jog(uint8_t j, int8_t d) {
  for (uint16_t i = 0; i < JOG_STEPS; i++) { stepMotor(j, d); delay(JOG_PERIOD_MS); }
  releaseCoils();
  Serial.print(F("jog motor ")); Serial.print(j + 1); Serial.print(d > 0 ? F(" +") : F(" -")); Serial.print(F(" counters "));
  Serial.print(cum[0]); Serial.print(','); Serial.print(cum[1]); Serial.print(','); Serial.println(cum[2]);
}

void setup() {
  Serial.begin(115200);
  for (uint8_t j = 0; j < 3; j++) for (uint8_t b = 0; b < 4; b++) { pinMode(MOTOR_PINS[j][b], OUTPUT); digitalWrite(MOTOR_PINS[j][b], LOW); }
  pinMode(PIN_ESTOP, INPUT_PULLUP); pinMode(PIN_START, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_ESTOP), onEstop, FALLING);
  Serial.println(F("ROBOT_stepper_runner (NOT physically validated). Commands: G R X Z S 1+ 1- 2+ 2- 3+ 3-"));
  Serial.print(F("table: ")); Serial.print(F(ROBOT_METHOD_NAME)); Serial.print(F(", intervals ")); Serial.println(ROBOT_NUM_INTERVALS);
  Serial.println(F("Put the arm in the HOME pose (-45,-45,-45 deg), then send Z, then G."));
}

void loop() {
  static char pending = 0;
  if (digitalRead(PIN_START) == LOW) { delay(30); if (digitalRead(PIN_START) == LOW) { runTable(false); while (digitalRead(PIN_START) == LOW) {} } }
  if (!Serial.available()) return;
  char c = Serial.read();
  if (pending) {                                                              // second character of a jog command
    uint8_t j = pending - '1'; pending = 0;
    if (c == '+') jog(j, 1); else if (c == '-') jog(j, -1);
    return;
  }
  switch (c) {
    case 'G': case 'g': runTable(false); break;
    case 'R': case 'r': runTable(true); break;
    case 'Z': case 'z': cum[0] = cum[1] = cum[2] = 0; Serial.println(F("counters set to 0 (home)")); break;
    case 'S': case 's':
      Serial.print(F("counters ")); Serial.print(cum[0]); Serial.print(','); Serial.print(cum[1]); Serial.print(','); Serial.print(cum[2]);
      Serial.print(F("  end-of-table ")); Serial.print(ROBOT_FINAL_CUM[0]); Serial.print(','); Serial.print(ROBOT_FINAL_CUM[1]); Serial.print(','); Serial.println(ROBOT_FINAL_CUM[2]);
      break;
    case '1': case '2': case '3': pending = c; break;
    default: break;
  }
}
