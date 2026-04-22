#include <Arduino.h>
#include <WiFi.h>
#include "esp_wifi.h"

const char* TARGET_SSID = "iPhone (2)"; // Keep this as your 2.4GHz network
uint8_t target_bssid[6];
bool bssid_found = false;

// --- THE NON-BLOCKING BUFFER ---
volatile bool new_data = false;
int8_t csi_buffer[128];
int csi_len = 0;

void csi_data_callback(void *ctx, wifi_csi_info_t *data) {
    //if (!bssid_found || memcmp(data->mac, target_bssid, 6) != 0) return; 
    
    // Instantly copy data and get out of the callback so Wi-Fi doesn't crash
    if (!new_data) {
        csi_len = data->len;
        if (csi_len > 128) csi_len = 128; // Safety cap
        memcpy((void*)csi_buffer, data->buf, csi_len);
        new_data = true; // Tell the main loop to print it
    }
}

void setup() {
    Serial.begin(115200); 
    delay(3000);

    WiFi.mode(WIFI_STA);
    WiFi.disconnect();

    int n = WiFi.scanNetworks();
    for (int i = 0; i < n; ++i) {
        if (WiFi.SSID(i) == TARGET_SSID) {
            memcpy(target_bssid, WiFi.BSSID(i), 6);
            bssid_found = true;
            esp_wifi_set_channel(WiFi.channel(i), WIFI_SECOND_CHAN_NONE);
            break;
        }
    }

    if (!bssid_found) {
        Serial.println("Target not found.");
        while(1) delay(1000);
    }

    esp_wifi_set_promiscuous(true);
    
    // Broad filter to catch our Python Screamer packets
    wifi_promiscuous_filter_t sniff_filter = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA
    };
    esp_wifi_set_promiscuous_filter(&sniff_filter);
    
    wifi_csi_config_t csi_config = {
        .lltf_en = true, .htltf_en = true, .stbc_htltf2_en = true,
        .ltf_merge_en = true, .channel_filter_en = true,
        .manu_scale = false, .shift = false,
    };
    
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&csi_data_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

void loop() {
    // The main loop safely prints the data without crashing the Wi-Fi chip
    if (new_data) {
        Serial.print("CSI_DATA,");
        for (int i = 0; i < csi_len; i++) {
            Serial.print(csi_buffer[i]);
            Serial.print(",");
        }
        Serial.println();
        new_data = false; // Open the buffer for the next packet
    }
}