#!/bin/sh
# Put a freshly built binary into an existing macOS app bundle without re-copying the game data
# (tools/bundle_macos.sh builds the whole bundle): point it at the bundled SDL, re-sign.
# usage: tools/update_app_binary.sh <build dir> <app name>   e.g. build-awakening "Fire Emblem Awakening"
set -e
B=$1
APP="$B/$2.app"
BIN=$(ls "$APP/Contents/MacOS/")
cp "$B/$BIN" "$APP/Contents/MacOS/$BIN"
for lib in $(otool -L "$APP/Contents/MacOS/$BIN" | awk '/\/opt\/homebrew|\/usr\/local/ {print $1}'); do
  install_name_tool -change "$lib" "@executable_path/../Frameworks/$(basename "$lib")" "$APP/Contents/MacOS/$BIN" 2>/dev/null
done
codesign --force -s - "$APP" >/dev/null 2>&1
otool -L "$APP/Contents/MacOS/$BIN" | grep -E '/opt/homebrew|/usr/local' && { echo "still linked outside the bundle" >&2; exit 1; }
echo "updated $APP"
