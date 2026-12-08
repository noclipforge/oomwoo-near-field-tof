// Copy this file to wifi_secrets.h (same folder) and type YOUR Wi-Fi name and password between the quotes.
// wifi_secrets.h is git-ignored: it never gets committed.  Delete it to turn Wi-Fi off again.
// The ESP32 only joins 2.4 GHz Wi-Fi (not 5 GHz-only networks).
#define WIFI_SSID "your-wifi-name"
#define WIFI_PASS "your-wifi-password"
// OTA (over-the-air upload) stays OFF until you set your own long random password here; the firmware refuses to start OTA
// with this placeholder and prints ota=off(no password).  The TCP stream (port 3333) has no authentication: use a trusted LAN only.
#define OTA_PASS "change-me-to-a-long-random-password"
