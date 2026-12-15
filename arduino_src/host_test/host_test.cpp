// Host-side test of ROBOT_stepper_runner.ino against a mock Arduino API.
// usage: host_test <events_out.csv> <mode: run|run_back|estop|bad_counter> [estop_at_us]
// It records every coil-pattern change (time, motor, +1/-1 in step-count space) and prints the final counters.
#ifndef ROBOT_HOST_TEST
#define ROBOT_HOST_TEST
#endif
#include "Arduino.h"
#include <vector>
uint32_t mock_now_us = 0, mock_tick_us = 1, mock_estop_at_us = 0;
void (*mock_isr)() = nullptr;
SerialMock Serial;
static uint8_t pin_state[64];
static int estop_fired = 0;
uint32_t micros() {
  mock_now_us += mock_tick_us;
  if (mock_estop_at_us && !estop_fired && mock_now_us >= mock_estop_at_us) { estop_fired = 1; if (mock_isr) mock_isr(); }
  return mock_now_us;
}
unsigned long millis() { return mock_now_us / 1000; }
void delay(unsigned long ms) { mock_now_us += (uint32_t)ms * 1000; }
void pinMode(uint8_t, uint8_t) {}
void digitalWrite(uint8_t p, uint8_t v) { pin_state[p] = v; }
int digitalRead(uint8_t p) { return (p == 2 || p == 3) ? 1 : pin_state[p]; }
void attachInterrupt(uint8_t, void (*f)(), int) { mock_isr = f; }
struct Ev { uint32_t t; uint8_t m; int8_t d; };
static std::vector<Ev> events;
static int8_t last_idx[3] = {0, 0, 0};
static const uint8_t SEQ[8] = {1, 3, 2, 6, 4, 12, 8, 9};
static int idx_of(uint8_t pat) { for (int i = 0; i < 8; i++) if (SEQ[i] == pat) return i; return -1; }
void mock_pattern_hook(uint8_t j, uint8_t pat) {
  if (pat == 0) return;                                        // coil release
  int i = idx_of(pat);
  int dlt = (i - last_idx[j] + 8) & 7;
  int8_t d = (dlt == 1) ? 1 : (dlt == 7 ? -1 : 0);
  events.push_back({mock_now_us, j, d});
  last_idx[j] = i;
}
#include "ROBOT_stepper_runner.ino"
int main(int argc, char** argv) {
  const char* out = argv[1]; std::string mode = argv[2];
  if (argc > 3) mock_estop_at_us = (uint32_t)strtoul(argv[3], nullptr, 10);
  setup();
  if (mode == "bad_counter") { cum[0] = 5; Serial.in = "G"; }
  else if (mode == "estop") Serial.in = "G";
  else if (mode == "run_back") { cum[0] = ROBOT_FINAL_CUM[0]; cum[1] = ROBOT_FINAL_CUM[1]; cum[2] = ROBOT_FINAL_CUM[2]; for (int j = 0; j < 3; j++) { /* phase irrelevant for counting */ } Serial.in = "R"; }
  else Serial.in = "G";
  while (Serial.available()) loop();
  FILE* f = fopen(out, "w"); fprintf(f, "t_us,motor,dir\n");
  long net[3] = {0, 0, 0};
  for (auto& e : events) { fprintf(f, "%u,%d,%d\n", e.t, e.m + 1, e.d); net[e.m] += e.d; }
  fclose(f);
  printf("HOST_TEST_RESULT mode=%s events=%zu net=%ld,%ld,%ld counters=%d,%d,%d halted=%d pins_low=%d\n", mode.c_str(), events.size(), net[0], net[1], net[2],
         (int)cum[0], (int)cum[1], (int)cum[2], (int)g_halted, (int)(pin_state[22] + pin_state[23] + pin_state[24] + pin_state[25] + pin_state[26] + pin_state[27] + pin_state[28] + pin_state[29] + pin_state[30] + pin_state[31] + pin_state[32] + pin_state[33] == 0));
  return 0;
}
