// Minimal host-side mock of the Arduino API, ONLY to compile and exercise ROBOT_stepper_runner.ino on a PC.
// It does not model any electrical or mechanical behaviour.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <string>
#define PROGMEM
#define pgm_read_byte(a) (*(const uint8_t*)(a))
#define pgm_read_dword(a) (*(const uint32_t*)(a))
#define F(x) ((const __FlashStringHelper*)(x))
struct __FlashStringHelper;
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2
#define HIGH 1
#define LOW 0
#define FALLING 2
#define digitalPinToInterrupt(p) (p)
extern uint32_t mock_now_us;
extern uint32_t mock_tick_us;
extern uint32_t mock_estop_at_us;   // 0 = never
extern void (*mock_isr)();
uint32_t micros();
unsigned long millis();
void delay(unsigned long ms);
void pinMode(uint8_t, uint8_t);
void digitalWrite(uint8_t, uint8_t);
int digitalRead(uint8_t);
void attachInterrupt(uint8_t, void (*f)(), int);
void mock_pattern_hook(uint8_t motor, uint8_t pattern);
struct SerialMock {
  std::string in;
  size_t pos = 0;
  void begin(long) {}
  int available() { return (int)(in.size() - pos); }
  int read() { return pos < in.size() ? in[pos++] : -1; }
  void print(const char* s) { fputs(s, stdout); }
  void print(const __FlashStringHelper* s) { fputs((const char*)s, stdout); }
  void print(char c) { fputc(c, stdout); }
  void print(int v) { printf("%d", v); }
  void print(unsigned v) { printf("%u", v); }
  void print(long v) { printf("%ld", v); }
  void print(unsigned long v) { printf("%lu", v); }
  void print(float v, int d = 2) { printf("%.*f", d, v); }
  void println(const char* s) { puts(s); }
  void println(const __FlashStringHelper* s) { puts((const char*)s); }
  void println(int v) { printf("%d\n", v); }
  void println(unsigned v) { printf("%u\n", v); }
  void println(long v) { printf("%ld\n", v); }
  void println(unsigned long v) { printf("%lu\n", v); }
};
extern SerialMock Serial;
