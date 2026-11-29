#!/usr/bin/env bash
# Cai dat OTA Agent len Raspberry Pi 1 lan duy nhat (tu lan sau khong can SSH).
set -euo pipefail

INSTALL_ROOT="/opt/pill-counter"
CONFIG_DIR="/etc/pill-counter"

sudo mkdir -p "${INSTALL_ROOT}/device" "${INSTALL_ROOT}/models/releases" "${CONFIG_DIR}" /run/pill-counter
sudo cp -r "$(dirname "$0")"/* "${INSTALL_ROOT}/device/"

if [ ! -f "${CONFIG_DIR}/device.env" ]; then
  sudo cp "${INSTALL_ROOT}/device/device.env.example" "${CONFIG_DIR}/device.env"
  sudo chmod 600 "${CONFIG_DIR}/device.env"
  echo "Da tao ${CONFIG_DIR}/device.env — hay dien OTA_SERVER_URL va OTA_MACHINE_API_KEY."
fi

sudo cp "${INSTALL_ROOT}/device/systemd/pill-ota.service" /etc/systemd/system/
sudo cp "${INSTALL_ROOT}/device/systemd/pill-ota.timer" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pill-ota.timer

echo "Da cai xong pill-ota.timer. Kiem tra log bang: journalctl -u pill-ota.service -f"
