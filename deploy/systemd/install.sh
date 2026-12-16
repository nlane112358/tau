#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $EUID -ne 0 ]]; then echo 'Run via sudo after building binaries' >&2; exit 1; fi
for binary in tau-ingest tau-backfill tau-verify; do
    test -x "target/release/$binary"
done
if ! getent group tau >/dev/null; then groupadd --system tau; fi
if ! id tau >/dev/null 2>&1; then
    useradd --system --gid tau --home-dir /var/lib/tau --shell /usr/sbin/nologin tau
fi
install -d -m 0750 -o tau -g tau /var/lib/tau /var/lib/tau/archive
install -d -m 0750 -o root -g tau /etc/tau
for binary in tau-ingest tau-backfill tau-verify; do
    install -m 0755 "target/release/$binary" "/usr/local/bin/$binary"
done
if [[ ! -e /etc/tau/databento.toml ]]; then
    install -m 0640 -o root -g tau configs/databento.toml /etc/tau/databento.toml
fi
if [[ ! -e /etc/tau/databento.env ]]; then
    install -m 0600 -o root -g root deploy/systemd/databento.env.example /etc/tau/databento.env
fi
install -m 0644 deploy/systemd/tau-ingest.service /etc/systemd/system/tau-ingest.service
install -m 0755 deploy/systemd/tau-history-sync /usr/local/bin/tau-history-sync
install -m 0644 deploy/systemd/tau-history-sync.{service,timer} /etc/systemd/system/
systemctl daemon-reload
printf '%s\n' 'Installed without starting. Set the API key and confirm data permissions, then sudo systemctl enable --now tau-ingest.'
