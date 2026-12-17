#!/bin/bash
# Run this on the GPU server:
#   bash deploy/setup_vm.sh      (from the project folder)
# It installs what is missing (Docker, NVIDIA container toolkit) and starts the app on port 80.
set -e
cd "$(dirname "$0")/.."     # the project folder

echo "== 1. GPU check"
# the Deep Learning image installs the NVIDIA driver on first boot, this can take a few minutes
for i in $(seq 1 30); do
  if nvidia-smi; then break; fi
  echo "driver not ready yet, waiting 20 s ..."
  sleep 20
done

echo "== 2. Docker"
if ! sudo docker compose version >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh     # official Docker install script (includes compose)
fi

echo "== 3. NVIDIA container toolkit (lets Docker containers use the GPU)"
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo "== 4. Start the app (first start downloads the two models, ~4 GB)"
sudo APP_PORT=80 docker compose up -d --build

echo "== done. Follow the start-up log with:  sudo docker compose -f $(pwd)/docker-compose.yml logs -f app"
