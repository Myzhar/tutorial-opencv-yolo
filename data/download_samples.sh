#!/usr/bin/env bash
#
# Fetch the two canonical Ultralytics sample images used by the tests.
# They are not committed to this repository so that it stays MIT-only.
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

curl -fsSL -o "${HERE}/bus.jpg"    https://ultralytics.com/images/bus.jpg
curl -fsSL -o "${HERE}/zidane.jpg" https://ultralytics.com/images/zidane.jpg

echo "Downloaded:"
ls -1 "${HERE}"/*.jpg
