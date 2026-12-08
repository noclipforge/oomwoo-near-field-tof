// bench_logger.ino -- logs every frame / every zone of 1 or 2 VL53L7CX over USB serial.
//
// STATUS: this version (0.6.1) was used for all recordings in bench/data (1 or 2 sensors, USB or Wi-Fi).
// Two sensors: each on its own I2C bus (TWO_BUSES 1, see "user settings" below).
//
// Library (Arduino IDE > Library Manager): "STM32duino VL53L7CX" version 1.0.3
// (driver revision string VL53L7CX_1.2.3). Its library.properties says architectures=stm32,sam,
// so the IDE may print a "may be incompatible" warning for ESP32; it compiles and runs.
//
// Output, default compact mode (OUT_COMPACT 1), one line per frame, fixed-width base-64 text (alphabet below):
//   C,sensor,frame,ts_ms,temp_c,T,nzones,payload,xx
//   payload = for each zone 0..63: nt(1 char) [ambient+spads (7 chars) only if FULL_FIELDS] then per target slot
//             t=0..T-1 ONE 11-char number = dist_mm(int16, bits 0-15) | status(8 bits, 16-23) | signal(24 bits,
//             clamped, 24-47) | sigma(16 bits, clamped, 48-63); ambient+spads = ambient(24 bits, clamped) | spads(16 bits, clamped)<<24.
//   Digits of a base-64 number are most significant first. Alphabet: 0-9 A-Z a-z - _  (no comma, text safe).
//   xx = XOR of all bytes of the line from the leading 'C' to the last payload character, 2 hex digits.
// Output, old text mode (OUT_COMPACT 0), BAUD below:
//   #...                                   comment / header / error lines
//   F,sensor,frame,ts_ms,temp_c            one per frame
//   Z,zone,nt,ambient,spads, then for each target slot t=0..T-1: dist_mm,status,signal,sigma
//                                        64 lines after each F line (zone 0..63); T = targets per zone
// T is set in ONE place: VL53L7CX_NB_TARGET_PER_ZONE in the library config (see bench/README.md,
// default 1, use 2 or 3). This sketch reads that macro, so it needs no change.
// With T>1, slots t >= nt are not real targets (their values are junk): use nt to tell.
// signal/ambient are kcps/SPAD, sigma is what the driver reports (mm; UNSURE of scaling).
// status 5 and 9 mean "valid" per the driver comments; every other value is logged as-is.

#include <Arduino.h>
#include <Wire.h>
#include <vl53l7cx_class.h>
#include <esp_task_wdt.h>

// ---------------- user settings ----------------
#define NUM_SENSORS      2          // 1 or 2
#define PIN_SDA          21         // sensor 0 SDA (and sensor 1 too when TWO_BUSES == 0)
#define PIN_SCL          22         // sensor 0 SCL (and sensor 1 too when TWO_BUSES == 0)
#define PIN_LPN_0        25         // sensor 0 LPn
#define PIN_LPN_1        26         // sensor 1 LPn (used only when NUM_SENSORS == 2)
// Two sensors (0.6.0): TWO_BUSES 1 = sensor 1 has its OWN I2C bus on PIN_SDA_1 / PIN_SCL_1 (ESP32 controller Wire1).
//   Both sensors then keep the default address 0x29, nothing is moved at boot, and a board restart (opening the serial port
//   restarts it) cannot leave a sensor at a stale address.  Each sensor also keeps its own pull-ups, as with one sensor.
// TWO_BUSES 0 = old wiring: both sensors share GPIO21/22, sensor 0 is moved to 0x2A at boot (see ADDR_SENSOR_0).
#define TWO_BUSES        1
#define PIN_SDA_1        32         // sensor 1 SDA when TWO_BUSES == 1
#define PIN_SCL_1        33         // sensor 1 SCL when TWO_BUSES == 1
#define I2C_HZ           1000000UL  // 1 MHz (sensor maximum). Fallback: 400000UL (proven on the bench), or 100000UL on long/loose wires
#define BAUD             460800   // 921600 overran the CH340 (bytes lost in every compact frame); compact needs ~25 KB/s
// Two sensors at 15 Hz would need ~45 KB/s, i.e. ~98% of the 460800-baud USB link (~46 KB/s), so frames would be
// late or skipped.  10 Hz each is ~30 KB/s (~65%).  Change here if the integrity check says 12 or 15 still fit.
#if NUM_SENSORS == 2
#define RANGING_HZ       10
#else
#define RANGING_HZ       15
#endif
#define TARGET_ORDER     VL53L7CX_TARGET_ORDER_CLOSEST   // or VL53L7CX_TARGET_ORDER_STRONGEST
#define INTEGRATION_MS   0          // 0 = leave chip default (value read back and printed)
#define SHARPENER_PCT    -1         // -1 = leave default (printed); 0..99 to set
// Addresses in the library's 8-bit style: 0x52 = default (7-bit 0x29); 0x54 = 7-bit 0x2A.
#define ADDR_SENSOR_0    0x54       // used only when NUM_SENSORS == 2 and TWO_BUSES == 0 (sensor 0 moves off the default)
#define ADDR_SENSOR_1    0x52       // stays at default
// ------------------------------------------------

static const char FW_VERSION[] = "bench_logger 0.6.1 (compact, 1 MHz, 1-2 sensors, USBHOLD) build " __DATE__ " " __TIME__;   // the build stamp lets ota_upload.py verify the new image is running

// ---------------- output format ----------------
// OUT_COMPACT 1 (default): ONE line per frame (see "Output" at the top / #CFG_FMT header). Much less data
//   than the old text format, plus a checksum so dropped/garbled bytes are detected by capture.py.
// OUT_COMPACT 0: the old F/Z text format (64+1 lines per frame), unchanged.
// FULL_FIELDS 1 (compact only): also send ambient and spads per zone (default 0: not sent, CSV columns empty).
#define OUT_COMPACT      1
#define FULL_FIELDS      0
// PRINT_NET_IDS 1 prints network identifiers (the board's mac= and access-point bssid= values) in the Wi-Fi status lines.
// Default 0: they are not printed, so logs and files you share contain no network identifiers.
#define PRINT_NET_IDS    0
// WIFI_COMPAT_PMF_OFF 1 joins as plain WPA2-PSK with protected management frames (PMF) off.  Try it only if the board keeps
// dropping and cannot rejoin on a mixed WPA2/WPA3 network.  Default 0: the Wi-Fi core's own defaults.
#define WIFI_COMPAT_PMF_OFF 0

// ---------------- optional Wi-Fi ----------------
// If a file wifi_secrets.h exists next to this sketch (copy wifi_secrets.example.h and fill it in
// YOURSELF; it is git-ignored), the board joins that Wi-Fi and serves the SAME text stream on TCP
// port WIFI_PORT to one PC at a time (bench/tools/capture.py tcp:oomwoo-bench.local).  USB serial
// keeps working either way.  Without the file the sketch behaves exactly like 0.1.
// SECURITY: the TCP stream (no authentication) and OTA are for a TRUSTED LAN only.  OTA is started only when
// wifi_secrets.h defines OTA_PASS with your own long random password (not the placeholder from the example file);
// otherwise the board prints ota=off(no password) and never calls ArduinoOTA.begin().
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#endif
#if defined(WIFI_SSID) && defined(WIFI_PASS)
#define USE_WIFI 1
#include <WiFi.h>
#include <esp_wifi.h>
#include <lwip/sockets.h>
#include <errno.h>
#include <Update.h>
#include <ESPmDNS.h>
#include <ArduinoOTA.h>
#define WIFI_PORT 3333
#define WIFI_HOST "oomwoo-bench"
static WiFiServer server(WIFI_PORT);
static WiFiClient client;
#else
#define USE_WIFI 0
#endif

// Every line goes to USB serial and, if connected, to the Wi-Fi client.  Header lines printed during
// setup are also kept so a PC that connects later still gets them (opening TCP does not reboot).
#if USE_WIFI
// Non-blocking TCP output (0.5.4).  The core's NetworkClient::write() retries a 1 s select() up to 10 times and
// restarts the count after every partial send, so on a slow link one frame could block loop() for 10 s or more:
// fewer frames per second, slow OTA, and watchdog restarts.  Here bytes are queued and sent with MSG_DONTWAIT
// from loop(); when the queue cannot take a whole chunk, that chunk (normally one whole frame line) is dropped and
// counted, and the rest of a partly dropped line is skipped so the PC never sees a broken line.
static uint8_t txq[32768];
static size_t txHead = 0, txLen = 0;          // queued bytes: txq[txHead .. txHead+txLen)
static uint32_t txDropped = 0, txLastProgress = 0;
static bool txSkipToNl = false;
static void txReset() { txHead = txLen = 0; txSkipToNl = false; }
static void txQueue(const uint8_t *b, size_t n) {
  if (txSkipToNl || txLen + n > sizeof(txq)) {
    if (!txSkipToNl) txDropped++;
    txSkipToNl = !(n && b[n - 1] == '\n');   // resume after the end of the dropped line
    return;
  }
  if (txHead + txLen + n > sizeof(txq)) { memmove(txq, txq + txHead, txLen); txHead = 0; }
  memcpy(txq + txHead + txLen, b, n);
  txLen += n;
}
static void txPump() {                        // called from loop(): send what the socket takes now, never wait
  if (!client) { txReset(); return; }
  if (!txLen) { txLastProgress = millis(); return; }
  int fd = client.fd();
  if (fd < 0) { client.stop(); txReset(); return; }
  int r = send(fd, txq + txHead, txLen, MSG_DONTWAIT);
  if (r > 0) {
    txHead += r; txLen -= r; txLastProgress = millis();
    if (!txLen) txHead = 0;
  } else if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
    client.stop(); txReset();                 // PC gone
  } else if (millis() - txLastProgress > 5000) {
    client.stop(); txReset();                 // no progress for 5 s: drop the PC, it can reconnect
  }
}
#endif

class TeeOut : public Print {
 public:
  bool keep = true;
  String hdr;
  size_t write(uint8_t c) override { return write(&c, 1); }
  size_t write(const uint8_t *b, size_t n) override {
    Serial.write(b, n);
    if (keep && hdr.length() < 4000) hdr.concat((const char *)b, n);
#if USE_WIFI
    if (client && client.connected()) {
      txQueue(b, n);
      txPump();
    } else if (client) {
      client.stop(); txReset();                     // PC closed the capture: release it at once
    }
#endif
    return n;
  }
};
static TeeOut OUT;

// Same driver class; assumeAddress() only tells the driver which address the chip ALREADY answers on (0.6.0).
class BenchToF : public VL53L7CX {
 public:
  using VL53L7CX::VL53L7CX;
  void assumeAddress(uint8_t addr8) { _dev.platform.address = addr8; }
};

#if NUM_SENSORS == 2 && TWO_BUSES
#define BUS_1 Wire1
#else
#define BUS_1 Wire
#endif
static BenchToF sensor0(&Wire, PIN_LPN_0);
#if NUM_SENSORS == 2
static BenchToF sensor1(&BUS_1, PIN_LPN_1);
#endif

static VL53L7CX *S[2];
static bool ok[2] = {false, false};
static uint32_t frameNo[2] = {0, 0};
static uint32_t lastDataMs[2] = {0, 0};
static VL53L7CX_ResultsData results;   // shared; large, so global
static char buf[64 * (40 + 28 * VL53L7CX_NB_TARGET_PER_ZONE) + 100];   // one whole frame; sized from T (old text format; compact needs far less)

static void scanBus(TwoWire &w, const char *name) {
  OUT.print("# I2C scan "); OUT.print(name); OUT.print(" (7-bit addresses found):");
  int n = 0;
  for (uint8_t a = 1; a < 127; a++) {
    w.beginTransmission(a);
    if (w.endTransmission() == 0) { OUT.print(" 0x"); OUT.print(a, HEX); n++; }
  }
  OUT.println(n ? "" : " none");
}

static bool initOne(int i, uint8_t addr8) {
  VL53L7CX *s = S[i];
  OUT.print("# init sensor "); OUT.print(i); OUT.println(" (takes several seconds)...");
  int st = -1;
  for (int tries = 0; tries < 3 && st != 0; tries++) {
    if (tries) { OUT.print("# retry init sensor "); OUT.println(i); delay(500); }
    st = s->init_sensor(addr8);
  }
  if (st != 0) {
    OUT.print("# ERROR sensor "); OUT.print(i); OUT.print(" init_sensor failed, status="); OUT.println(st);
    return false;
  }
  uint8_t e = 0;
  e |= s->vl53l7cx_set_resolution(VL53L7CX_RESOLUTION_8X8);
  e |= s->vl53l7cx_set_ranging_mode(VL53L7CX_RANGING_MODE_CONTINUOUS);
  e |= s->vl53l7cx_set_ranging_frequency_hz(RANGING_HZ);
  e |= s->vl53l7cx_set_target_order(TARGET_ORDER);
  if (INTEGRATION_MS > 0) e |= s->vl53l7cx_set_integration_time_ms(INTEGRATION_MS);
  if (SHARPENER_PCT >= 0) e |= s->vl53l7cx_set_sharpener_percent(SHARPENER_PCT);
  if (e) { OUT.print("# ERROR sensor "); OUT.print(i); OUT.print(" a setting call failed, code="); OUT.println(e); return false; }

  uint8_t hz = 0, sharp = 0; uint32_t integ = 0; uint8_t order = 0;
  s->vl53l7cx_get_ranging_frequency_hz(&hz);
  s->vl53l7cx_get_integration_time_ms(&integ);
  s->vl53l7cx_get_sharpener_percent(&sharp);
  s->vl53l7cx_get_target_order(&order);
  OUT.print("#CFG,sensor="); OUT.print(i);
  OUT.print(",addr8=0x"); OUT.print(addr8, HEX);
  OUT.print(",bus="); OUT.print((NUM_SENSORS == 2 && TWO_BUSES && i == 1) ? "Wire1" : "Wire");
  OUT.print(",res=8x8,hz="); OUT.print(hz);
  OUT.print(",target_order="); OUT.print(order == VL53L7CX_TARGET_ORDER_CLOSEST ? "closest" : (order == VL53L7CX_TARGET_ORDER_STRONGEST ? "strongest" : "other"));
  OUT.print(",integration_ms="); OUT.print(integ);
  OUT.print(",sharpener_pct="); OUT.print(sharp);
  OUT.print(",targets_per_zone="); OUT.println((int)VL53L7CX_NB_TARGET_PER_ZONE);

  if (s->vl53l7cx_start_ranging() != 0) { OUT.print("# ERROR sensor "); OUT.print(i); OUT.println(" start_ranging failed"); return false; }
  lastDataMs[i] = millis();
  return true;
}

RTC_NOINIT_ATTR static uint32_t rtcMagic, rtcRestartCause, rtcLastDiscReason, rtcDiscCount, rtcFirstDrop;   // survive a software restart
static uint32_t discCount = 0, lastDiscReason = 0, lastDiscMs = 0, firstDropReason = 0;
static volatile bool wasUp = false;
static uint8_t kickedBssid[6] = {0};   // access point that dropped us: try another one first
static bool wdtOn = false;   // task watchdog actually registered for loop()
#if USE_WIFI
static bool netUp = false;
static bool otaOn = false;                   // true only after ArduinoOTA.begin() (needs a real OTA_PASS)
#ifdef OTA_PASS
static bool otaPasswordOk() { return OTA_PASS[0] != 0 && strcmp(OTA_PASS, "change-me-to-a-long-random-password") != 0; }
#else
static bool otaPasswordOk() { return false; }
#endif
static bool usbHold = false;   // 0.6.1: "USBHOLD" over USB serial turns Wi-Fi off until the next boot (no 45 s restart, no blocking rescans)
static void startNetServices() {
  MDNS.begin(WIFI_HOST);
  server.begin();
  server.setNoDelay(true);
  if (otaPasswordOk()) {
  ArduinoOTA.setHostname(WIFI_HOST);
  ArduinoOTA.setTimeout(5000);               // core default 1 s: one Wi-Fi pause aborted the upload
#ifdef OTA_PASS
  ArduinoOTA.setPassword(OTA_PASS);
#endif
  ArduinoOTA.onStart([]() { OUT.print("#OTA,start,rssi_dbm="); OUT.println(WiFi.RSSI()); if (client) client.stop(); txReset(); if (wdtOn) { esp_task_wdt_delete(NULL); wdtOn = false; } });
  ArduinoOTA.onEnd([]() { Serial.println("#OTA,done, rebooting"); Serial.flush(); });
  ArduinoOTA.onError([](ota_error_t e) { Serial.print("#OTA,error,"); Serial.print((int)e); Serial.print(",update="); Serial.print(Update.errorString()); Serial.print(",rssi_dbm="); Serial.println(WiFi.RSSI()); if (!wdtOn && esp_task_wdt_add(NULL) == ESP_OK) wdtOn = true; });
  ArduinoOTA.begin();
  otaOn = true;
  }
  netUp = true;
  { wifi_ap_record_t ap; if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) { OUT.print("#WIFI,link,authmode="); OUT.print((int)ap.authmode);
#if PRINT_NET_IDS
    OUT.print(",bssid="); OUT.print(WiFi.BSSIDstr());
#endif
    OUT.println(); } }
  OUT.print("#WIFI,connected,ip="); OUT.print(WiFi.localIP()); OUT.print(",port="); OUT.print(WIFI_PORT);
  OUT.print(",host="); OUT.print(WIFI_HOST); OUT.print(".local,ota=");
  OUT.println(otaOn ? "on(password)" : "off(no password)");
}
#endif

#if USE_WIFI
// Join; with WIFI_COMPAT_PMF_OFF 1, as plain WPA2-PSK with PMF off (the core enables PMF capability by default, which
// can make the board drop and fail to rejoin on a mixed WPA2/WPA3 network).
static void joinWifi(int32_t ch = 0, const uint8_t *bssid = nullptr) {
  WiFi.begin(WIFI_SSID, WIFI_PASS, ch, bssid, false);      // configure only
#if WIFI_COMPAT_PMF_OFF
  wifi_config_t c;
  esp_wifi_get_config(WIFI_IF_STA, &c);
  c.sta.pmf_cfg.capable = false;
  c.sta.pmf_cfg.required = false;
  c.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
  esp_wifi_set_config(WIFI_IF_STA, &c);
#endif
  esp_wifi_connect();
}
#endif

void setup() {
  // 0.6.0: the core's default TX buffer is 0, so every Serial.write() blocked loop() ~30 ms per frame line;
  // with two sensors at 10 Hz that left no time margin (frames silently skipped).  An 8 KB ring lets the UART drain in
  // the background while the next I2C read runs.  Must be set BEFORE Serial.begin() (the core refuses it after).
  Serial.setTxBufferSize(8192);
  Serial.begin(BAUD);
  delay(1500);
  OUT.println();
  OUT.print("#FW,"); OUT.println(FW_VERSION);
  OUT.print("#BOOT,reset_reason="); OUT.print((int)esp_reset_reason());
  if (rtcMagic == 0xB0057 && esp_reset_reason() == ESP_RST_SW) {
    OUT.print(",own_restart="); OUT.print(rtcRestartCause == 1 ? "wifi_down_45s" : "?"); OUT.print(",prev_first_drop_reason="); OUT.print((unsigned long)rtcFirstDrop);
    OUT.print(",prev_wifi_drops="); OUT.print((unsigned long)rtcDiscCount); OUT.print(",prev_last_drop_reason="); OUT.print((unsigned long)rtcLastDiscReason);
  }
  OUT.println();
  rtcMagic = 0;   // 1 power-on, 3 software (OTA/restart), 4 panic, 6/7 watchdog, 9 brown-out
  OUT.print("#DRIVER,"); OUT.println(VL53L7CX_API_REVISION);
  OUT.print("#COMMON,i2c_hz="); OUT.print(I2C_HZ); OUT.print(",baud="); OUT.print(BAUD);
  OUT.print(",num_sensors="); OUT.print(NUM_SENSORS);
  OUT.print(",two_buses="); OUT.println((NUM_SENSORS == 2 && TWO_BUSES) ? 1 : 0);
#if OUT_COMPACT
  OUT.print("#CFG_FMT,compact,line=C,sensor,frame,ts_ms,temp_c,T,nzones,payload,xor8hex;payload=per zone: nt(1 char)");
#if FULL_FIELDS
  OUT.print(",ambient24|spads16<<24(7 chars)");
#endif
  OUT.print(" then per target slot 11 chars=dist_mm(int16)|status8<<16|signal24<<24|sigma16<<48; digits are base64 MSB first, alphabet 0-9A-Za-z-_;xor8=XOR of line bytes from C to end of payload as 2 hex;ambient_spads_sent=");
  OUT.println(FULL_FIELDS ? "yes" : "no");
#else
  OUT.println("#CFG_FMT,text (old F/Z lines)");
  OUT.println("#COLS_F,F,sensor,frame,ts_ms,temp_c");
  OUT.println("#COLS_Z,Z,zone,nt,ambient_kcps_spad,spads then per target: dist_mm,status,signal_kcps_spad,sigma");
#endif


  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(I2C_HZ);
#if NUM_SENSORS == 2 && TWO_BUSES
  Wire1.begin(PIN_SDA_1, PIN_SCL_1);
  Wire1.setClock(I2C_HZ);
#endif

  S[0] = &sensor0;
#if NUM_SENSORS == 2
  S[1] = &sensor1;
#endif
  // begin() drives each LPn low => every sensor's I2C is disabled until its own init.
  sensor0.begin();
#if NUM_SENSORS == 2
  sensor1.begin();
#if TWO_BUSES
  ok[0] = initOne(0, 0x52);            // separate buses: both stay at the default address
  ok[1] = initOne(1, 0x52);
#else
  // Shared bus.  The chip keeps a changed address until it loses power, and opening the serial port restarts only the ESP32,
  // so after such a restart sensor 0 still answers at ADDR_SENSOR_0 while the driver would talk to the default
  // address (the move then fails and sensor 0 is lost).  Look first; if it is already there, just tell the driver.
  digitalWrite(PIN_LPN_0, HIGH);       // sensor 1 stays off (LPn low)
  delay(10);
  Wire.beginTransmission(ADDR_SENSOR_0 >> 1);
  if (Wire.endTransmission() == 0) {
    sensor0.assumeAddress(ADDR_SENSOR_0);
    OUT.println("# sensor 0 already at its moved address (board restarted without a power cut): not moving it again");
  }
  ok[0] = initOne(0, ADDR_SENSOR_0);   // moves sensor 0 to its new address while sensor 1 is still off
  ok[1] = initOne(1, ADDR_SENSOR_1);   // then sensor 1 wakes at the default address
#endif
#else
  ok[0] = initOne(0, 0x52);
#endif
  // Wi-Fi starts only AFTER the sensors are up: the radio's current spikes during the long sensor
  // init (firmware download over I2C) made init fail on the bench.
#if USE_WIFI
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  delay(100);
  // Scan first (a scan fails while a connection attempt is running): is the configured name visible?
  int n24 = WiFi.scanNetworks();
  bool seen = false;
  int rssi = 0, chan = 0;
  for (int k = 0; k < n24; k++) if (WiFi.SSID(k) == String(WIFI_SSID)) { if (!seen || WiFi.RSSI(k) > rssi) { rssi = WiFi.RSSI(k); chan = WiFi.channel(k); } seen = true; }
  OUT.print("#WIFI,scan,networks_seen="); OUT.print(n24); OUT.print(",configured_name_seen="); OUT.print(seen ? "yes" : "no");
  OUT.print(",configured_name_length="); OUT.print(strlen(WIFI_SSID));
  OUT.print(",rssi_dbm="); OUT.print(rssi); OUT.print(",channel="); OUT.print(chan);
#if PRINT_NET_IDS
  OUT.print(",mac="); OUT.print(WiFi.macAddress());
#endif
  OUT.print(",tx_power_qdbm="); OUT.println((int)WiFi.getTxPower());
  for (int k = 0; k < n24; k++) if (WiFi.SSID(k) == String(WIFI_SSID)) {   // more than one = several access points
    OUT.print("#WIFI,ap,");
#if PRINT_NET_IDS
    OUT.print("bssid="); OUT.print(WiFi.BSSIDstr(k)); OUT.print(",");
#endif
    OUT.print("channel="); OUT.print(WiFi.channel(k));
    OUT.print(",rssi_dbm="); OUT.println(WiFi.RSSI(k));
  }
  WiFi.scanDelete();
  WiFi.onEvent([](arduino_event_id_t ev, arduino_event_info_t info) {   // why the link drops (reason codes: 2/4 auth/assoc expire,
    discCount++;                                                     // 8 we left, 15 handshake timeout, 200 beacon timeout, 201 AP not found)
    lastDiscReason = info.wifi_sta_disconnected.reason;
    if (wasUp) { firstDropReason = lastDiscReason; wasUp = false; memcpy(kickedBssid, info.wifi_sta_disconnected.bssid, 6); }
    lastDiscMs = millis();
    Serial.print("#WIFI,dropped,reason="); Serial.println((unsigned long)lastDiscReason);
  }, ARDUINO_EVENT_WIFI_STA_DISCONNECTED);
  WiFi.setHostname(WIFI_HOST);
  WiFi.setTxPower(WIFI_POWER_19_5dBm);       // maximum: a weak link was the main cause of drops
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);                      // modem power-save made the board unreachable after a few minutes
  joinWifi();
  uint32_t w0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - w0 < 20000) delay(200);
  if (WiFi.status() == WL_CONNECTED) {
    startNetServices();
  } else {
    OUT.print("#WIFI,failed,status="); OUT.print((int)WiFi.status());
    OUT.println(seen ? " (name found: password is probably wrong)" : " (name not found: typo, capital letters, or a 5 GHz-only network)");
  }
#else
  OUT.println("#WIFI,off (no wifi_secrets.h)");
#endif
  scanBus(Wire, "Wire (GPIO21/22)");
#if NUM_SENSORS == 2 && TWO_BUSES
  scanBus(Wire1, "Wire1 (sensor 1 bus)");
#endif
  bool all = ok[0] && (NUM_SENSORS == 1 || ok[1]);
  OUT.println(all ? "#READY" : "#NOT_READY (see ERROR lines; fix wiring, then unplug and replug USB)");
  // watchdog: if loop() stalls > 10 s (e.g. a stuck network write), the board restarts by itself
  esp_task_wdt_config_t wdt = {.timeout_ms = 10000, .idle_core_mask = 0, .trigger_panic = true};
  esp_err_t we = esp_task_wdt_reconfigure(&wdt);      // fails if the core did not start the watchdog: then start it
  if (we != ESP_OK) we = esp_task_wdt_init(&wdt);
  wdtOn = (we == ESP_OK) && esp_task_wdt_add(NULL) == ESP_OK;
  OUT.println(wdtOn ? "#WDT,on,10s" : "#WDT,off (could not start)");
  OUT.keep = false;
}

#if USE_WIFI
static void serviceWifi() {
  if (usbHold) return;                       // 0.6.1: USB recording in progress, Wi-Fi switched off
  if (client && !client.connected()) client.stop();
  // keep-alive: rejoin if the link drops, (re)start the services once connected
  // Rejoin from scratch (disconnect + begin) every 15 s: WiFi.reconnect() kept failing with "sta is connecting"
  // after an OTA reboot (the access point had not yet dropped the old association).  Still down after 90 s -> restart.
  static uint32_t lastTry = 0, downSince = 0, lastNet = 0;
  uint32_t now = millis();
  if (now - lastNet > 10000) {               // status line every 10 s (serial + PC), for diagnosing links
    lastNet = now;
    OUT.print("#NET,up_s="); OUT.print(now / 1000); OUT.print(",wifi="); OUT.print((int)WiFi.status());
    OUT.print(",rssi_dbm="); OUT.print(WiFi.status() == WL_CONNECTED ? WiFi.RSSI() : 0);
    OUT.print(",client="); OUT.print(client.connected() ? 1 : 0);
#if PRINT_NET_IDS
    OUT.print(",bssid="); OUT.print(WiFi.status() == WL_CONNECTED ? WiFi.BSSIDstr() : String("-"));
#endif
    OUT.print(",first_drop_reason="); OUT.print((unsigned long)firstDropReason); OUT.print(",wifi_drops="); OUT.print((unsigned long)discCount); OUT.print(",last_drop_reason="); OUT.print((unsigned long)lastDiscReason); OUT.print(",last_drop_s_ago="); OUT.print(lastDiscMs ? (now - lastDiscMs) / 1000 : 0);
    OUT.print(",tx_queued="); OUT.print((unsigned)txLen); OUT.print(",tx_dropped_lines="); OUT.println((unsigned long)txDropped);
  }
  if (WiFi.status() != WL_CONNECTED) {
    if (!downSince) downSince = now ? now : 1;
    if (now - downSince > 45000) {           // a full restart always got back on: do it after 45 s
      Serial.println("#WIFI,down 45 s: restarting the board");
      rtcMagic = 0xB0057; rtcRestartCause = 1; rtcLastDiscReason = lastDiscReason; rtcDiscCount = discCount; rtcFirstDrop = firstDropReason;
      Serial.flush(); delay(50); ESP.restart();
    }
    if (now - lastTry > 12000) {              // scan, then join the strongest access point that did NOT just drop us
      lastTry = now;                          // (plain rejoins kept failing, reason 2; only a restart - which scans - worked)
      netUp = false;
      WiFi.disconnect(true);
      WiFi.mode(WIFI_OFF);
      delay(200);
      WiFi.mode(WIFI_STA);
      WiFi.setSleep(false);
      int n = WiFi.scanNetworks();
      int best = -1, bestAny = -1;
      for (int k = 0; k < n; k++) {
        if (WiFi.SSID(k) != String(WIFI_SSID)) continue;
        if (bestAny < 0 || WiFi.RSSI(k) > WiFi.RSSI(bestAny)) bestAny = k;
        if (memcmp(WiFi.BSSID(k), kickedBssid, 6) == 0) continue;
        if (best < 0 || WiFi.RSSI(k) > WiFi.RSSI(best)) best = k;
      }
      int pick = best >= 0 ? best : bestAny;
      Serial.print("#WIFI,rejoin,aps_seen="); Serial.print(n); Serial.print(",pick=");
      if (pick >= 0) {
        uint8_t bssid[6]; memcpy(bssid, WiFi.BSSID(pick), 6); int ch = WiFi.channel(pick);
        
#if PRINT_NET_IDS
        Serial.print(WiFi.BSSIDstr(pick));
#else
        Serial.print("ap");
#endif
        Serial.print(best >= 0 ? " (other AP)" : " (same AP)");
        WiFi.scanDelete();
        joinWifi(ch, bssid);
      } else {
        Serial.print("none");
        WiFi.scanDelete();
        joinWifi();
      }
      Serial.println();
      if (wdtOn) esp_task_wdt_reset();        // the scan takes ~2-3 s
    }
    return;
  }
  if (downSince) { downSince = 0; OUT.print("#WIFI,rejoined,first_drop_reason="); OUT.print((unsigned long)firstDropReason); OUT.print(",rssi_dbm="); OUT.println(WiFi.RSSI()); }
  wasUp = true;
  if (!netUp) startNetServices();
  txPump();
  if (otaOn) ArduinoOTA.handle();
  WiFiClient c = server.available();
  if (c) {                                   // a new PC connected: replace any old one
    if (client) client.stop();
    txReset();
    client = c;
    client.setNoDelay(true);
    static const char hello[] = "#WIFI,client connected; replaying the boot header\n";
    txQueue((const uint8_t *)hello, sizeof(hello) - 1);
    txQueue((const uint8_t *)OUT.hdr.c_str(), OUT.hdr.length());
    txPump();
  }
}
#endif

#if OUT_COMPACT
static const char B64[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
static inline char *putB64(char *p, uint64_t v, int digits) {    // fixed width, most significant digit first
  for (int d = digits - 1; d >= 0; d--) { p[d] = B64[v & 63]; v >>= 6; }
  return p + digits;
}
static inline uint32_t clampU(uint32_t v, uint32_t mx) { return v > mx ? mx : v; }

static void emitFrame(int i) {
  char *p = buf;
  p += snprintf(p, 80, "C,%d,%lu,%lu,%d,%d,64,", i, (unsigned long)frameNo[i], (unsigned long)millis(),
                (int)results.silicon_temp_degc, (int)VL53L7CX_NB_TARGET_PER_ZONE);
  for (int z = 0; z < 64; z++) {
    p = putB64(p, clampU(results.nb_target_detected[z], 63), 1);
#if FULL_FIELDS
    p = putB64(p, (uint64_t)clampU(results.ambient_per_spad[z], 0xFFFFFF) | ((uint64_t)clampU(results.nb_spads_enabled[z], 0xFFFF) << 24), 7);
#endif
    for (int t = 0; t < (int)VL53L7CX_NB_TARGET_PER_ZONE; t++) {
      int k = z * VL53L7CX_NB_TARGET_PER_ZONE + t;      // driver layout: zone-major, target-minor
      uint64_t v = (uint64_t)(uint16_t)results.distance_mm[k]
                 | ((uint64_t)results.target_status[k] << 16)
                 | ((uint64_t)clampU(results.signal_per_spad[k], 0xFFFFFF) << 24)
                 | ((uint64_t)clampU(results.range_sigma_mm[k], 0xFFFF) << 48);
      p = putB64(p, v, 11);
    }
  }
  uint8_t x = 0;
  for (const char *q = buf; q < p; q++) x ^= (uint8_t)*q;
  *p++ = ',';
  { static const char HX[] = "0123456789ABCDEF"; *p++ = HX[x >> 4]; *p++ = HX[x & 15]; }
  *p++ = '\n';
  OUT.write((const uint8_t *)buf, p - buf);
}
#else
static void emitFrame(int i) {
  int n = 0;
  n += snprintf(buf + n, sizeof(buf) - n, "F,%d,%lu,%lu,%d\n", i, (unsigned long)frameNo[i], (unsigned long)millis(), (int)results.silicon_temp_degc);
  for (int z = 0; z < 64; z++) {
    n += snprintf(buf + n, sizeof(buf) - n, "Z,%d,%u,%lu,%lu", z, (unsigned)results.nb_target_detected[z],
                  (unsigned long)results.ambient_per_spad[z], (unsigned long)results.nb_spads_enabled[z]);
    for (int t = 0; t < (int)VL53L7CX_NB_TARGET_PER_ZONE; t++) {
      int k = z * VL53L7CX_NB_TARGET_PER_ZONE + t;      // driver layout: zone-major, target-minor
      n += snprintf(buf + n, sizeof(buf) - n, ",%d,%u,%lu,%u", (int)results.distance_mm[k], (unsigned)results.target_status[k],
                    (unsigned long)results.signal_per_spad[k], (unsigned)results.range_sigma_mm[k]);
    }
    n += snprintf(buf + n, sizeof(buf) - n, "\n");
  }
  if (n >= (int)sizeof(buf)) { OUT.println("# WARN frame buffer overflow, frame truncated"); n = sizeof(buf) - 1; }
  OUT.write((const uint8_t *)buf, n);
}
#endif

// Runtime settings over USB serial (0.5.11), one line each: "SHARP <0..99>" (sharpener %), "INTEG <2..1000>" (integration ms),
// "USBHOLD" (0.6.1): Wi-Fi off until the next boot, so a Wi-Fi drop can never restart the board during a USB recording.
// The sensor is stopped, changed and restarted; a "#CFG,changed,..." line reports the values read back.
static void serviceCommands() {
  static char line[32]; static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r') { if (n < sizeof(line) - 1) line[n++] = c; continue; }
    line[n] = 0; if (!n) continue; n = 0;
    if (!strcmp(line, "USBHOLD")) {            // 0.6.1: recorder asks for USB-only operation until the next boot
#if USE_WIFI
      usbHold = true; netUp = false;
      if (client) client.stop();
      WiFi.disconnect(true); WiFi.mode(WIFI_OFF);
#endif
      OUT.println("#CFG,usbhold=1 (Wi-Fi off until the next boot; no Wi-Fi restart)");
      continue;
    }
    int v = -1; bool sh = !strncmp(line, "SHARP ", 6), in = !strncmp(line, "INTEG ", 6);
    if (sh || in) v = atoi(line + 6);
    for (int i = 0; i < NUM_SENSORS; i++) {
      if (!ok[i] || v < 0) continue;
      S[i]->vl53l7cx_stop_ranging();
      uint8_t e = sh ? S[i]->vl53l7cx_set_sharpener_percent((uint8_t)v) : S[i]->vl53l7cx_set_integration_time_ms((uint32_t)v);
      uint8_t sp = 0; uint32_t it = 0;
      S[i]->vl53l7cx_get_sharpener_percent(&sp); S[i]->vl53l7cx_get_integration_time_ms(&it);
      e |= S[i]->vl53l7cx_start_ranging();
      OUT.print("#CFG,changed,sensor="); OUT.print(i); OUT.print(",sharpener_pct="); OUT.print(sp);
      OUT.print(",integration_ms="); OUT.print(it); OUT.print(",err="); OUT.println(e);
    }
    if (v < 0) { OUT.print("# unknown command: "); OUT.println(line); }
  }
}

void loop() {
  static uint32_t lastWarn = 0;
  if (wdtOn) esp_task_wdt_reset();
  serviceCommands();
#if USE_WIFI
  serviceWifi();
#endif
  for (int i = 0; i < NUM_SENSORS; i++) {
    if (!ok[i]) continue;
    uint8_t ready = 0;
    uint8_t st = S[i]->vl53l7cx_check_data_ready(&ready);
    if (st != 0) {
      if (millis() - lastWarn > 2000) { OUT.print("# WARN sensor "); OUT.print(i); OUT.print(" check_data_ready error "); OUT.println(st); lastWarn = millis(); }
      continue;
    }
    if (ready) {
      st = S[i]->vl53l7cx_get_ranging_data(&results);
      if (st != 0) { OUT.print("# WARN sensor "); OUT.print(i); OUT.print(" get_ranging_data error "); OUT.println(st); continue; }
      frameNo[i]++;
      lastDataMs[i] = millis();
      emitFrame(i);
    } else if (millis() - lastDataMs[i] > 2000 && millis() - lastWarn > 2000) {
      OUT.print("# WARN sensor "); OUT.print(i); OUT.println(" no data for 2 s");
      lastWarn = millis();
    }
  }
  delay(1);
}
