# Ocarina Native

The goal here was to play the **The Legend of Zelda: Ocarina of Time** remake on my AYN Odin 3 Portal. Not a version of it with
corners cut until it runs, but the game as it was made: its original picture, with its own upscaler (running on the NPU), every plant and shadow in place, no input lag, at a frame rate that is real and
evenly paced.

Made and tested on and for the AYN Odin 3 and Odin 3 Portal (Snapdragon 8 Elite, Adreno 830, 16 GB, Android 15) in Standard Performance mode, with help from Claude.

## Where it comes from

Ocarina Native builds on [droidplay-core](https://github.com/enjoyerofslop/droidplay-core), an Android port of [nxnative](https://github.com/seedds/nxnative). Single fixes were taken from
[BananaNative](https://git.eden-emu.dev/moceure/BananaNative) where they help this game. The shaders are translated with Ryujinx's shader translator, and the
handheld's packing runs on python.org's Python for Android with Capstone, Zstandard's decoder and SPIRV-Tools. The NPU runtimes (Microsoft's ONNX Runtime and Qualcomm's AI runtime) are not in the app: it downloads them when accepting Qualcomm's license, which is one tap away.

Other games' profiles, nxnative's Mac and iOS players and DroidPlay's desktop apps for
Windows, Linux and the Mac, and other inherited parts this game does not use, were thinned out.

The game's own code runs natively on the handheld's CPU, and its graphics are replayed on the GPU through Vulkan, with its shaders
translated for it. You bring your own copy of your game, the handheld prepares the rest. It is made for one game and one version (title
`0400486024DEC000`, version 1.1.1), and neither this repository nor the app holds any game file, key or other Nintendo content.

## Authentic first

- **The game's own picture.** By default it draws at the game's original size, 1440x810, with its own anti-aliasing, and goes to the screen's 1080p
  through the game's own upscaler, the neural network it ships with. On a Snapdragon 8 Elite or 8 Gen 2 that network can run on the NPU, which hands some ms of GPU time back to the game. Shadows default to the size a docked Switch 2 draws them.
- **Nothing taken out.** No setting removes anything from the game or thins out its world. Settings change how it is drawn and paced, never what is in it.
- **Real frames, evenly paced.** No frame generation and no interpolation: every frame shown is one the game made. The frame rates on offer are the ones the
  screen shows evenly (30 fps is every frame for exactly four refreshes of the 120 Hz screen), and each frame is queued for its refresh through Vulkan's display
  timing, so 30 fps looks like 30 fps and not like a stutter between 40 and 24.
- **Speed found, not faked.** Where a place ran slow, the cause was found and fixed in the code with Perfetto system traces that carry the Adreno's counters
  and the Vulkan render stages, read in Perfetto and Android Performance Analyzer. All of the game's 489 places were measured for shader and graphics pipeline optimization. The app reports each frame's CPU and GPU time separately to Android's performance hints (ADPF), so the handheld clocks for the work that is actually there.
- **No gimmicks.** The app never slows the game by itself and does not pin the GPU's clock by default. It runs on the handheld's own Qualcomm driver, except on the
  Snapdragon 8 Gen 2, where that driver runs out of memory in Hyrule Field: there it runs on Mesa's open-source Turnip driver, which the app carries, built from
  Mesa's source. You can also try a driver you bring.

**Status:** in development. In passes over the first place of each of the 45 stages, with the frame rate unlocked, 39 ran at 30 fps or more, 16 of them at 40 or more. Five were under 30: those are still getting worked on. But even steady 24 fps is very playable here.

## What you need

- **The game as a `.nup` file**, your own copy, version 1.1.1 (v131072): about 26 GB. Keep it on the device: the game reads its files from it.
- **An Android handheld or phone with an Adreno GPU and 12 GB of RAM or more**, on Android 10 or later. Supported: the AYN Odin 3 and Odin 3 Portal on Android 15.
  Experimental: AYN's Snapdragon 8 Gen 2 handhelds (Odin 2, Odin 2 Mini, Odin 2 Portal, Thor); an Odin 2 Portal runs the game at about 20 to 40 fps on their
  defaults, depending on the place. The game's screen says which of the two your device is; any other is not tested but may play. Mali GPUs are not supported. The NPU upscaler needs a Snapdragon 8 Elite
  or 8 Gen 2, and the NPU switch an AYN handheld.
- **Free space:** about 10 GB besides the `.nup` while the device prepares the game, about 4 GB kept once it is ready, and about half a gigabyte for the shaders'
  cache after the first start.
- **The app:** grab it in [Releases](https://github.com/steinpdh/ocarina-native/releases), or build it ([Building the app](docs/android.md#building-the-app)).

## Getting started

1. **Install the APK** on the device.
2. **Open Ocarina Native and tap "Pick your game's .nup"**, then choose the file. The device then prepares the game from it: checking the dump, code rewritten for Android, about 43,000
   shaders translated for its GPU, and their pack. That takes about 40 minutes on an Odin 3, with its progress on the screen and in a notification. You can
   pause it and leave. It resumes from where it was. The game then appears in the launcher.
3. **Press Play.** On a device whose NPU can run the game's upscaler, the app first offers to set that up ([The NPU](docs/android.md#the-npu)). The first start
   then prepares the shaders for the handheld's graphics driver, before the game starts: about 14 minutes on an Odin 3 and 25 on a Snapdragon 8 Gen 2, with how far it is on the screen. You can
   leave and come back. What is done is kept. **Play now** on that screen starts the game at once and compiles the rest while you play, with short stops in
   places seen first. Later starts take a few seconds.

## Settings

Most of the settings in the launcher can also be changed while the game runs: Back (the controller's or the handheld's) slides in the
in-game menu. A new game starts with:

| Setting | Default | Choices |
|---|---|---|
| Game language | American English | The game's other 14 languages |
| 3D resolution | 1440x810 (75 %, Original: the game's original size) | 1707x960, 1280x720, 960x540, Dynamic |
| Frame rate | 30 fps | Unlocked, or a fixed rate the screen shows evenly (60, 40, 30, 24 or 20 fps on a 120 Hz screen) |
| Shadow quality | Medium: 1600 px shadow maps, as a docked Switch 2 | Low: 1000 px, as in handheld mode; High: 3072 px |
| Upscaler | Game's own | Bicubic, Snapdragon GSR, AMD FSR 1, ScaleForce |
| Game's sharpening | 100 % (as the game made it) | 0 % (off) up to 100 %, with the game's own upscaler |
| Anti-aliasing | Original | Original + FXAA |
| Performance overlay | Off | Frame rate, Full |
| Overlay transparency | 0 % (a solid background) | up to 100 % (the numbers alone over the game) |
| Keep the GPU clock up | Off | On (Adreno) |
| Fast CPU cores for rendering | On | Off (devices whose CPU cores differ in speed) |
| Start with the game | Off | On (the app's icon starts the game, without the launcher) |
| Controller face buttons | By position | By label, Custom (each button on its own) |
| Game rumble | On | Off |
| Rumble strength | 100 % | 0 % up to 300 % |
| Game's upscaler on the NPU | Off until set up | On (Snapdragon 8 Elite or 8 Gen 2) |
| GPU driver | The system's own (Turnip, built in, on the Snapdragon 8 Gen 2) | A driver package you add |

On AYN's Snapdragon 8 Gen 2 handhelds a new game starts at 1280x720 with AMD FSR 1 and FXAA, the frame rate unlocked, on the built-in Turnip driver:
the game's own upscaler takes a larger share of that GPU's frame. The game's upscaler, with its network's middle on the NPU, stays a choice. These handhelds run a build of the game's host of their own, so nothing made for them changes how the game
runs on the Odin 3 ([dm/android/gen2](dm/android/gen2/README.md)).

Each setting says what it does and costs on the settings screen. More on [docs/android.md](docs/android.md#settings). A setting changed in the launcher
while the game runs reaches the game when you go back to it. The ones it reads only at its start (shadow resolution, language, GPU driver, rumble) offer a
restart first.

## Saves

Your save stays in the app's own storage, so updating the app keeps it. The game's screen in the launcher exports it as a zip, imports one and puts back an earlier one. Uninstalling the app deletes the save:
export it first. More: [Saves](docs/android.md#saves).

## If something goes wrong

The game's log is `Android/data/dev.ocarinanative/files/log.txt` on the device (the start before is kept as `log.prev.txt`), and the app logs to logcat as
`OcarinaNative` (`adb logcat -s OcarinaNative`). Lines starting with `[RED]` say what went wrong. More: [Logs and diagnostics](docs/android.md#logs-and-diagnostics).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) to build, test and send changes.

## License

GPL-3.0-or-later as a whole ([COPYING](COPYING)). The parts keep their own licenses: nxnative's and droidplay-core's code is MIT ([LICENSE](LICENSE)), and
third-party code keeps its own (`dm/third_party`).

Ocarina Native is not affiliated with or endorsed by Nintendo. Nintendo Switch and The Legend of Zelda are trademarks of Nintendo.
