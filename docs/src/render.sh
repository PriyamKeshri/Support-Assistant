#!/bin/sh
# Draws the README images from the HTML pages here, in light and dark, at 2x, into docs/.
# Needs Google Chrome, and a connection for the fonts. Usage: sh docs/src/render.sh
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

render() {  # page width height
  for theme in light dark; do
    "$CHROME" --headless=new --hide-scrollbars --force-device-scale-factor=2 \
      --default-background-color=00000000 --virtual-time-budget=8000 \
      --window-size="$2,$3" --screenshot="../$1-$theme.png" "file://$PWD/$1.html?theme=$theme" 2>/dev/null
  done
}

render banner 1000 320
render architecture 920 506
render retrieval 920 262
