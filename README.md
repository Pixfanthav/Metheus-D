<h1 align="center">Metheus-D</h1>

The source code of Metheus-D, the Dimensity edition of [Metheus](https://github.com/Pixfanthav/Metheus). Metheus-D generates images on the NPU of MediaTek Dimensity devices, without root, as an ordinary app.

As far as we know, as of December 2026, Metheus-D is the first open-source app that generates 1024×1024 images on a Dimensity NPU without root ([comparison](https://github.com/Pixfanthav/Metheus/blob/main/docs/RELATED-WORK-D.md)).

The supported chips, the download and the place to report a problem are on the [Metheus-D page](https://github.com/Pixfanthav/Metheus/blob/main/README-D.md) in the Metheus repository. This repository holds the source only. The app (APK) is on the [Metheus-D 0.3.0 release](https://github.com/Pixfanthav/Metheus/releases/tag/d-v0.3.0) there.

## Build

The app is built like [Metheus](https://github.com/Pixfanthav/Metheus/blob/main/docs/BUILDING.md), with the Dimensity flavor: `./gradlew assembleDGithubRelease`. The NPU engine is in `app/src/d/cpp` and is built with `build_kdengine.ps1` there.

## License

GPL-3.0 (`LICENSE`). Third-party notices are in `NOTICE.md` and `app/src/main/assets/`. The models have their own licenses, listed in [Metheus](https://github.com/Pixfanthav/Metheus#license).

MediaTek and Dimensity are trademarks of MediaTek Inc. Metheus-D is not affiliated with MediaTek and is not endorsed by MediaTek.

AI was used during development.
