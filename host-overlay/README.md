# Existing-Host CUDA Overlay (`host-overlay/`)

Drop-in NVIDIA CUDA + Flagship Model + `tty8` Kiosk + 1-Second Neural Voice Power-Button overlay for an existing Linux + Docker + NVIDIA CDI host running upstream **[`seeARMS/keystone`](https://github.com/seeARMS/keystone)**.

> **New bare-metal appliance PC?** Use **[`../appliance-installer/`](../appliance-installer/README.md)** instead — it automatically installs the open-source Rust `nvdriver` (`nvidia_rs.ko`) kernel driver, Docker + CDI, all 15 Hugging Face AI models, and the full `tty1` interactive Setup Wizard & 8-Tab Configuration Center.

## Quick Apply Onto Upstream `seeARMS/keystone`

```bash
# 1. Clone upstream Keystone into /opt/keystone
sudo git clone https://github.com/seeARMS/keystone.git /opt/keystone

# 2. Copy the overlay files (leaves upstream container image 100% untouched via sitecustomize.py:ro)
sudo cp -r gpu_all scripts sounds /opt/keystone/
sudo cp docker-compose.cuda.yml docker-compose.ollama.yml docker-compose.whisper.yml docker-compose.mediamtx.yml /opt/keystone/
sudo cp .env.example /opt/keystone/.env
sudo cp config.appliance.example.yaml /opt/keystone/config.yaml
sudo chmod 0600 /opt/keystone/.env

# 3. Edit /opt/keystone/.env & /opt/keystone/config.yaml with your Protect IP, LAN IP, and a fresh DB password:
#    openssl rand -hex 32
sudo nano /opt/keystone/.env
sudo nano /opt/keystone/config.yaml

# 4. Install GPU autoconfig, VRAM warmup, locked 3-action tty8 kiosk console, & 1s voice power button
sudo install -m 0755 /opt/keystone/scripts/gpu-autoconfig.py /usr/local/bin/keystone-gpu-autoconfig
sudo install -m 0755 /opt/keystone/scripts/vram-warmup.py /usr/local/bin/keystone-vram-warmup
sudo install -m 0755 /opt/keystone/scripts/keystone-console.py /usr/local/bin/keystone-console
sudo install -m 0644 /opt/keystone/scripts/keystone.service /etc/systemd/system/keystone.service
sudo /opt/keystone/scripts/install-powerbtn.sh

sudo systemctl daemon-reload
sudo systemctl enable --now keystone.service
```

See **[`../BUILD_README.md`](../BUILD_README.md)** and **[`../TROUBLESHOOTING.md`](../TROUBLESHOOTING.md)** for full operational and multi-GPU scaling details.
