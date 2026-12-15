#!/usr/bin/env bash
set -euo pipefail
OUT=${1:-/tmp/qf_caps}
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=${PYTHONPATH:-/tmp/qfpy}
N_HTTP=${N_HTTP:-500}; N_DNS=${N_DNS:-600}; N_MQTT=${N_MQTT:-350}; N_TLS=${N_TLS:-400}
mkdir -p "$OUT"
cd "$OUT"

cap() {
  local iface=$1 filter=$2 pcap=$3; shift 4
  tcpdump -i "$iface" -s 0 -U -w "$pcap" "$filter" 2>/dev/null &
  local pid=$!
  sleep 1
  "$@"
  sleep 1
  kill -INT $pid; wait $pid || true
  echo "$pcap: $(stat -c %s "$pcap") bytes"
}

cap lo "tcp port 8080" http.pcap -- python3 "$HERE/traffic_gen.py" http "$N_HTTP" 1

IFACE=$(ip route show default | awk '{print $5; exit}')
cap "$IFACE" "udp port 53" dns.pcap -- python3 "$HERE/traffic_gen.py" dns "$N_DNS" 2

printf 'listener 1883 127.0.0.1\nallow_anonymous true\n' > mosq.conf
mosquitto -c mosq.conf -d
sleep 1
cap lo "tcp port 1883" mqtt.pcap -- python3 "$HERE/traffic_gen.py" mqtt "$N_MQTT" 3
pkill -f "mosquitto -c mosq.conf" || true

openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 2 \
  -subj "/CN=qf-test.local" 2>/dev/null
openssl s_server -accept 4433 -cert cert.pem -key key.pem -www -alpn h2,http/1.1 -quiet \
  >/dev/null 2>&1 &
SPID=$!
sleep 1
cap lo "tcp port 4433" tls.pcap -- python3 "$HERE/traffic_gen.py" tls "$N_TLS" 4
kill $SPID || true
rm -f key.pem cert.pem mosq.conf
ls -la "$OUT"
