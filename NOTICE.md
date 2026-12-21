# Notice

`app/src/d/cpp/kd_neuron.h` is an independently written C dynamic loader for the `libneuronusdk_adapter*.mtk.so` library that is already on the device, using the standard Android NDK `<android/NeuralNetworksTypes.h>` enums. Its library search order and NNAPI-shaped symbol names follow Google LiteRT's [`litert/vendors/mediatek/neuron_adapter_api.cc`](https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/mediatek/neuron_adapter_api.cc) (Apache-2.0, upstream `main` as of December 2026). No code, headers or binaries from LiteRT or MediaTek are copied or bundled.

The other third-party parts and the models' licenses are listed in `app/src/main/assets/` (`NOTICE.txt`, `*_LICENSE.txt`, `THIRD_PARTY.txt`).
