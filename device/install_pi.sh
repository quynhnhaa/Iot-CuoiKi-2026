#!/usr/bin/env bash
# Cai dat OTA Agent len Raspberry Pi 1 lan duy nhat (tu lan sau khong can SSH).
set -euo pipefail

INSTALL_ROOT="/opt/pill-counter"
CONFIG_DIR="/etc/pill-counter"

# User chay chuong trinh may dem (hardware-pi4): duoc phep "sudo -n systemctl start pill-ota.service"
# va ghi tep khoa me. Chay script bang "sudo" tu user do, hoac dat PILL_APP_USER=<user>.
APP_USER="${PILL_APP_USER:-${SUDO_USER:-$USER}}"
if [ "${APP_USER}" = "root" ] && [ -z "${PILL_APP_USER:-}" ]; then
  echo "LOI: dang chay bang root nen khong biet user chay chuong trinh may dem." >&2
  echo "     Chay lai tu user do: sudo bash device/install_pi.sh  (hoac PILL_APP_USER=pi bash device/install_pi.sh)" >&2
  exit 1
fi
if ! id "${APP_USER}" >/dev/null 2>&1; then
  echo "LOI: khong co user ${APP_USER}" >&2
  exit 1
fi

sudo mkdir -p "${INSTALL_ROOT}/device" "${INSTALL_ROOT}/models/releases" "${CONFIG_DIR}"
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

# Chuong trinh may dem (hardware-pi4/stepper*_cam.py) chay bang user thuong va tu nap model tu
# models/current. Web xuat ban model -> goi POST <pi>:5000/api/update_model -> chuong trinh chay
# "sudo -n systemctl start pill-ota.service" (chi cho phep dung lenh nay) roi nap lai model.
APP_GROUP="$(id -gn "${APP_USER}")"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SYSTEMCTL="$(command -v systemctl)"

# Tao /run/pill-counter ben vung qua moi lan reboot (/run la tmpfs). Chuong trinh may dem ghi tep
# khoa me /run/pill-counter/batch.running -> nhom cua APP_USER phai ghi duoc (mau: systemd/pill-counter.tmpfiles.conf).
echo "d /run/pill-counter 0775 root ${APP_GROUP} -" | sudo tee /etc/tmpfiles.d/pill-counter.conf >/dev/null
sudo systemd-tmpfiles --create /etc/tmpfiles.d/pill-counter.conf

SUDOERS_TMP="$(mktemp)"
echo "${APP_USER} ALL=(root) NOPASSWD: ${SYSTEMCTL} start pill-ota.service" > "${SUDOERS_TMP}"
if sudo visudo -cf "${SUDOERS_TMP}" >/dev/null; then
  sudo install -m 440 "${SUDOERS_TMP}" /etc/sudoers.d/pill-counter-ota
else
  echo "LOI: quy tac sudoers khong hop le, bo qua. Web se khong goi Pi cap nhat model duoc." >&2
fi
rm -f "${SUDOERS_TMP}"

# Khong restart service AI nao: chuong trinh may dem tu nap lai model sau khi OTA doi ban.
if sudo grep -q '^OTA_AI_SERVICE=' "${CONFIG_DIR}/device.env"; then
  sudo sed -i 's/^OTA_AI_SERVICE=.*/OTA_AI_SERVICE=/' "${CONFIG_DIR}/device.env"
else
  echo "OTA_AI_SERVICE=" | sudo tee -a "${CONFIG_DIR}/device.env" >/dev/null
fi

# self_test.py can ncnn + numpy: dung venv cua hardware-pi4 (README hardware-pi4, buoc 2).
HW_PY="${REPO_ROOT}/hardware-pi4/.venv/bin/python"
if [ -x "${HW_PY}" ] && ! sudo grep -q '^OTA_SELF_TEST_PYTHON=' "${CONFIG_DIR}/device.env"; then
  echo "OTA_SELF_TEST_PYTHON=${HW_PY}" | sudo tee -a "${CONFIG_DIR}/device.env" >/dev/null
elif [ ! -x "${HW_PY}" ]; then
  echo "LUU Y: chua co ${HW_PY}. Cai venv hardware-pi4 truoc (README hardware-pi4) roi dat OTA_SELF_TEST_PYTHON trong ${CONFIG_DIR}/device.env."
fi

# Ban cu cai pill-ai.service (chay camera.py rieng) -> tranh chap camera voi chuong trinh may dem: go bo.
if [ -f /etc/systemd/system/pill-ai.service ]; then
  sudo systemctl disable --now pill-ai.service || true
  sudo rm -f /etc/systemd/system/pill-ai.service
  sudo systemctl daemon-reload
fi

echo "Da cai xong. OTA chay 1 lan khi khoi dong; con lai web goi Pi khi xuat ban model. Kiem tra log bang: journalctl -u pill-ota.service -f"
