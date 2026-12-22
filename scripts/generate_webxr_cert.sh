#!/usr/bin/env bash
set -euo pipefail

mkdir -p certs
pc_ip="${1:-}"
subject_alt_name="DNS:pico-webxr.local,IP:127.0.0.1"

if [[ -z "${pc_ip}" || "${pc_ip}" == "PC_LAN_IP" ]]; then
  echo "No real PC LAN IP was provided; generating a localhost-only certificate."
  echo "For Pico browser access, rerun with your actual PC LAN IP, for example:"
  echo "  bash scripts/generate_webxr_cert.sh 192.168.1.23"
elif [[ "${pc_ip}" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
  subject_alt_name="${subject_alt_name},IP:${pc_ip}"
else
  echo "Invalid IPv4 address: ${pc_ip}" >&2
  echo "Use the actual PC LAN IP, for example: bash scripts/generate_webxr_cert.sh 192.168.1.23" >&2
  exit 2
fi

openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout certs/webxr_key.pem \
  -out certs/webxr_cert.pem \
  -days 365 \
  -subj "/CN=pico-webxr.local" \
  -addext "subjectAltName=${subject_alt_name}"

echo "Wrote certs/webxr_cert.pem and certs/webxr_key.pem"
echo "Included subjectAltName: ${subject_alt_name}"
