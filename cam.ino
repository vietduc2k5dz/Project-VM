
#include <Arduino.h>

void setup() {
  Serial.begin(115200);
  delay(1500);

  Serial.println("===== ESP32-S3 TEST =====");

  Serial.printf("Chip: %s\n", ESP.getChipModel());
  Serial.printf("CPU: %u MHz\n", ESP.getCpuFreqMHz());

  Serial.printf("Flash: %u MB\n",
                ESP.getFlashChipSize() / 1048576);

  Serial.printf("PSRAM: %u MB\n",
                ESP.getPsramSize() / 1048576);

  if (psramFound()) {
    Serial.println("PSRAM: OK");
  } else {
    Serial.println("PSRAM: ERROR");
  }
}

void loop() {
  Serial.println("ESP32-S3 Running...");
  delay(1000);
}
