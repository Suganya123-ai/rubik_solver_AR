# SPD Copilot Bridge (Android app for the XREAL Beam Pro)

Uses the **XREAL glasses' own camera** (the Eye add-on) for SPD Copilot, and shows the
guide on the glasses. The Mac can't read that camera (the glasses expose no video
interface to it); on the Beam Pro it can be switched on with XREAL's libraries, the
same way as in the Rubik's cube tutor's bridge app.

```
glasses' camera ─► this app (Beam Pro) ──ws://<laptop>:8766/feed──► SPD Copilot on the laptop
                   (whole view, 1280 px JPEG,                         (python main.py --source bridge)
                    one frame in flight)          ◄── reply: the current instruction (shown on the phone)
glasses display ◄── guide pictures ◄──────────────── ws://<laptop>:8766/view (the glasses view, ~10/s)
```

The laptop does all the work (tray tracking, instrument detection, hand tracking,
guidance, speech). The Beam Pro sends the camera picture and shows what comes back.

## Credit and licence

Built on the open-source **XR Cam** by Aloim
(<https://github.com/Aloim/Xreal-One-Pro-Eye-RGB-Camera-feed-on-Android>, MIT, see
`LICENSE`): it worked out how to switch the camera on (XREAL's native library sets the
glasses' USB configuration, `NRBSPSetUsbConfigAll`; the glasses reconnect with a video
interface and the picture arrives as H.265 over USB). Added here: `TrayUploader.kt`
(sends the picture), `GuideReceiver.kt` (receives the guide) and `GlassesScreen.kt`
(shows it on the glasses).

XREAL's two native libraries are **not** in this repository. Run `./get_xreal_libs.sh`
once to copy them from the XR Cam project.

## Build and install

Needs the Android SDK (platform 35, build-tools) and Java 17+.

```
./get_xreal_libs.sh
echo "sdk.dir=/path/to/android/sdk" > local.properties
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk     # glasses unplugged while installing
```

It installs as **SPD Copilot Bridge** (`com.spdcopilot.bridge`), next to the cube apps.

## Use

1. Laptop: `python main.py --source bridge` (add `--mode glasses` if you like). The
   laptop window shows the address to type on the phone, e.g. `My-MacBook.local:8766`.
2. Laptop and Beam Pro on the same network (a phone hotspot works; hotel Wi-Fi usually
   doesn't). Check from the Beam Pro's browser: `http://<address>/` should say
   "SPD Copilot bridge is running".
3. Beam Pro: open **SPD Copilot Bridge**, type the laptop's address (the **name** is
   better than the number: a hotspot gives the laptop a new number when it reconnects),
   plug in the glasses, tap **OK** on the USB prompt, tap **Start the guide**, and tap
   **OK** on the second prompt straight away (the glasses reconnect with the camera on).
4. The guide appears on the glasses and the phone; the current instruction is under it.

Buttons on the phone:

| Button | What it does |
|---|---|
| **Send 1280 px** | sharpness of the pictures sent: 960 (fastest) → 1280 → 1600 (sharpest) |
| **Glasses: guide only / picture** | guide only = black background, see-through on the lenses; picture = the camera picture with the guide |
| **Camera / Guide** | the phone shows the raw camera picture or the guide |
| **Close** | stops |

## Status (24 Nov 2026)

Built and checked against the laptop with a simulated phone (frames in at ~24/s on the
same machine, guide pictures out, instruction text back). **Not yet run on the Beam Pro
with the glasses.** Things to check on the device:

- the Eye camera's view covers the whole tray mat at a usable size (the detector was
  trained on an overhead iPhone; head-mounted frames will need recording and fine-tuning);
- frames per second over the hotspot at 1280 px, and the delay of the guide;
- the camera picture's orientation (`bridge.flip` in `config/settings.yaml`).
