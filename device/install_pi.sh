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

# Goi AI Pi 4 NCNN (model/deploy/pi4_ncnn) chay bang pill-ai.service, doc model OTA tu models/current.
# Chi cai khi chay script tu ban checkout repo day du (co thu muc model/deploy/pi4_ncnn).
NCNN_PACKAGE="$(cd "$(dirname "$0")" && pwd)/../model/deploy/pi4_ncnn"
AI_DIR="${INSTALL_ROOT}/ai"
if [ -f "${NCNN_PACKAGE}/infer_ncnn.py" ]; then
  sudo mkdir -p "${AI_DIR}"
  sudo cp "${NCNN_PACKAGE}"/*.py "${NCNN_PACKAGE}/requirements.txt" "${AI_DIR}/"
  if [ ! -x "${AI_DIR}/.venv/bin/python" ]; then
    sudo python3 -m venv "${AI_DIR}/.venv"
  fi
  sudo "${AI_DIR}/.venv/bin/pip" install -r "${AI_DIR}/requirements.txt"
  sudo cp "${INSTALL_ROOT}/device/systemd/pill-ai.service" /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl enable pill-ai.service
  # self_test.py can ncnn + numpy de chay smoke test NCNN: dung chung venv cua goi AI.
  if ! sudo grep -q '^OTA_SELF_TEST_PYTHON=' "${CONFIG_DIR}/device.env"; then
    echo "OTA_SELF_TEST_PYTHON=${AI_DIR}/.venv/bin/python" | sudo tee -a "${CONFIG_DIR}/device.env" >/dev/null
  fi
  echo "Da cai goi AI NCNN vao ${AI_DIR} va bat pill-ai.service (chay sau khi co ban model OTA dau tien)."
else
  echo "LUU Y: khong thay ${NCNN_PACKAGE}; bo qua cai goi AI NCNN va pill-ai.service."
  if ! /usr/bin/python3 -c "import numpy, ncnn" >/dev/null 2>&1; then
    echo "LUU Y: /usr/bin/python3 chua co numpy/ncnn. Goi model production co smoke_tests NCNN can OTA_SELF_TEST_PYTHON=/duong/dan/.venv/bin/python trong ${CONFIG_DIR}/device.env."
  fi
fi

echo "Da cai xong pill-ota.timer va tmpfiles.d. Kiem tra log bang: journalctl -u pill-ota.service -f"
