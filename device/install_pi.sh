#!/usr/bin/env bash
# Cai dat OTA Agent len Raspberry Pi 1 lan duy nhat (tu lan sau khong can SSH).
set -euo pipefail

INSTALL_ROOT="/opt/pill-counter"
CONFIG_DIR="/etc/pill-counter"

sudo mkdir -p "${INSTALL_ROOT}/device" "${INSTALL_ROOT}/models/releases" "${CONFIG_DIR}"
sudo cp -r "$(dirname "$0")"/* "${INSTALL_ROOT}/device/"

if [ ! -f "${CONFIG_DIR}/device.env" ]; then
  sudo cp "${INSTALL_ROOT}/device/device.env.example" "${CONFIG_DIR}/device.env"
  sudo chmod 600 "${CONFIG_DIR}/device.env"
  echo "Da tao ${CONFIG_DIR}/device.env — hay dien OTA_SERVER_URL va OTA_MACHINE_API_KEY."
fi

# Tao /run/pill-counter ben vung qua moi lan reboot (/run la tmpfs)
sudo cp "${INSTALL_ROOT}/device/systemd/pill-counter.tmpfiles.conf" /etc/tmpfiles.d/pill-counter.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/pill-counter.conf

sudo cp "${INSTALL_ROOT}/device/systemd/pill-ota.service" /etc/systemd/system/
sudo cp "${INSTALL_ROOT}/device/systemd/pill-ota.timer" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pill-ota.timer

if ! /usr/bin/python3 -c "import numpy, onnxruntime" >/dev/null 2>&1; then
  echo "LUU Y: /usr/bin/python3 chua co numpy/onnxruntime. Neu goi model production co smoke_tests ONNX, hay dat OTA_SELF_TEST_PYTHON=/duong/dan/.venv/bin/python trong ${CONFIG_DIR}/device.env."
fi

echo "Da cai xong pill-ota.timer va tmpfiles.d. Kiem tra log bang: journalctl -u pill-ota.service -f"
