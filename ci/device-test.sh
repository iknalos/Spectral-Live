#!/usr/bin/env bash
# Runs inside the emulator job (no camera there):
#   1. instrumented tests: ONNX Runtime for Android with the synthetic packages;
#   2. the app starts, shows its screen and stays up (screenshot);
#   3. an update in place: a newer build installs over the old one.
set -euo pipefail
PKG=com.iknalos.spectrallive
mkdir -p shots

echo "== 1. instrumented tests"
gradle connectedDebugAndroidTest --no-daemon

echo "== 2. start the app"
VERSION_CODE=1 gradle installDebug --no-daemon
adb logcat -c
adb shell am start -W -n "$PKG/.MainActivity"
sleep 8
adb exec-out screencap -p > shots/home.png
[ -s shots/home.png ] || { echo "::error::empty screenshot"; exit 1; }
if ! adb shell pidof "$PKG" > /dev/null; then
  adb logcat -d | tail -200
  echo "::error::the app is not running after start"; exit 1
fi
if adb logcat -d | grep -q "FATAL EXCEPTION"; then
  adb logcat -d | grep -A 40 "FATAL EXCEPTION"
  echo "::error::the app crashed"; exit 1
fi
adb shell am force-stop "$PKG"

echo "== 3. update in place to build 99999"
VERSION_CODE=99999 gradle assembleDebug --no-daemon
adb install -r app/build/outputs/apk/debug/app-debug.apk
VC_LINE=$(adb shell dumpsys package "$PKG" | grep -m1 versionCode || true)
echo "installed: $VC_LINE"
case "$VC_LINE" in
  *versionCode=99999*) ;;
  *) echo "::error::the update did not install over the old build"; exit 1 ;;
esac
adb shell am start -W -n "$PKG/.MainActivity"
sleep 6
adb exec-out screencap -p > shots/after-update.png
adb shell pidof "$PKG" > /dev/null || { echo "::error::the app does not start after the update"; exit 1; }
echo "device test passed"
