/* SPDX-License-Identifier: GPL-3.0-only */
/* kd_neuron.h -- Dynamic loader for the device's MediaTek NeuronAdapter
 * (libneuronusdk_adapter*.mtk.so), opened at run time via dlopen/dlsym.
 * Uses standard Android NDK <android/NeuralNetworksTypes.h> enums and NNAPI-shaped C
 * declarations following Google LiteRT (litert/vendors/mediatek/neuron_adapter_api.cc, Apache-2.0).
 * No MediaTek SDK headers or binaries are included or used.
 */
#pragma once

#include <android/NeuralNetworksTypes.h>
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
} NeuronRuntimeVersion;

typedef struct {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t *dimensions;
    float scale;
    int32_t zeroPoint;
} NeuronOperandType;

typedef struct NeuronModel NeuronModel;
typedef struct NeuronCompilation NeuronCompilation;
typedef struct NeuronExecution NeuronExecution;
typedef struct NeuronMemory NeuronMemory;
typedef struct NeuronDevice NeuronDevice;

typedef struct {
    void *lib;
    const char *lib_name;
    NeuronRuntimeVersion version;
    uint32_t num_devices;
    NeuronDevice *devices[8];
    const char *device_names[8];
    NeuronDevice *mdla;
    const char *mdla_name;
    const char *mdla_desc;
    char mdla_tag[32];

    int (*getVersion)(NeuronRuntimeVersion *);
    int (*getDeviceCount)(uint32_t *);
    int (*getDevice)(uint32_t, NeuronDevice **);
    int (*getL1MemorySizeKb)(uint32_t *);
    int (*Device_getName)(const NeuronDevice *, const char **);
    int (*Device_getDescription)(const NeuronDevice *, const char **);

    int (*Model_create)(NeuronModel **);
    void (*Model_free)(NeuronModel *);
    int (*Model_addOperand)(NeuronModel *, const NeuronOperandType *);
    int (*Model_setOperandValue)(NeuronModel *, int32_t, const void *, size_t);
    int (*Model_addOperation)(NeuronModel *, int32_t, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
    int (*Model_identifyInputsAndOutputs)(NeuronModel *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
    int (*Model_finish)(NeuronModel *);
    int (*Model_relaxComputationFloat32toFloat16)(NeuronModel *, bool);
    int (*Model_getSupportedOperationsForDevices)(const NeuronModel *, const NeuronDevice *const *, uint32_t, bool *);
    int (*Model_restoreFromCompiledNetwork)(NeuronModel **, NeuronCompilation **, const void *, size_t);

    int (*Compilation_create)(NeuronModel *, NeuronCompilation **);
    int (*Compilation_createForDevices)(NeuronModel *, const NeuronDevice *const *, uint32_t, NeuronCompilation **);
    int (*Compilation_setPreference)(NeuronCompilation *, int32_t);
    int (*Compilation_setPriority)(NeuronCompilation *, int32_t);
    int (*Compilation_setOptimizationString)(NeuronCompilation *, const char *);
    int (*Compilation_setL1MemorySizeKb)(NeuronCompilation *, uint32_t);
    int (*Compilation_setOptimizationHint)(NeuronCompilation *, uint32_t);     /* 1: one execution spread over the NPU's cores */
    int (*Compilation_finish)(NeuronCompilation *);
    void (*Compilation_free)(NeuronCompilation *);
    int (*Compilation_getCompiledNetworkSize)(NeuronCompilation *, size_t *);
    int (*Compilation_storeCompiledNetwork)(NeuronCompilation *, void *, size_t);

    int (*Execution_create)(NeuronCompilation *, NeuronExecution **);
    void (*Execution_free)(NeuronExecution *);
    int (*Execution_setInput)(NeuronExecution *, int32_t, const NeuronOperandType *, const void *, size_t);
    int (*Execution_setOutput)(NeuronExecution *, int32_t, const NeuronOperandType *, void *, size_t);
    int (*Execution_setInputFromMemory)(NeuronExecution *, int32_t, const NeuronOperandType *, const NeuronMemory *, size_t, size_t);
    int (*Execution_setOutputFromMemory)(NeuronExecution *, int32_t, const NeuronOperandType *, const NeuronMemory *, size_t, size_t);
    int (*Execution_setPreference)(NeuronExecution *, int32_t);
    int (*Execution_setPriority)(NeuronExecution *, int32_t);
    int (*Execution_setBoostHint)(NeuronExecution *, uint8_t);
    int (*Execution_compute)(NeuronExecution *);
    int (*Execution_setReusable)(NeuronExecution *, bool);

    int (*Memory_createFromFd)(size_t, int, int, size_t, NeuronMemory **);
    void (*Memory_free)(NeuronMemory *);
} NeuronAPI;

static int neuron_api_load(NeuronAPI *api) {
    memset(api, 0, sizeof(*api));
    static const char *const names[] = {
        "libneuronusdk_adapter.12.mtk.so",
        "libneuronusdk_adapter.11.mtk.so",
        "libneuronusdk_adapter.10.mtk.so",
        "libneuronusdk_adapter.9.mtk.so",
        "libneuronusdk_adapter.8.mtk.so",
        "libneuronusdk_adapter.mtk.so",
    };
    for (int i = 0; i < (int)(sizeof(names) / sizeof(names[0])); i++) {
        void *h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (h) {
            api->lib = h;
            api->lib_name = names[i];
            break;
        }
    }
    if (!api->lib) return -1;

#define NLOAD_REQ(field, sym) do { \
    *(void **)(&api->field) = dlsym(api->lib, sym); \
    if (!api->field) return -2; \
} while (0)
#define NLOAD_OPT(field, sym) do { \
    *(void **)(&api->field) = dlsym(api->lib, sym); \
} while (0)

    NLOAD_REQ(getVersion, "Neuron_getVersion");
    NLOAD_REQ(getDeviceCount, "Neuron_getDeviceCount");
    NLOAD_REQ(getDevice, "Neuron_getDevice");
    NLOAD_OPT(getL1MemorySizeKb, "Neuron_getL1MemorySizeKb");
    NLOAD_REQ(Device_getName, "NeuronDevice_getName");
    NLOAD_OPT(Device_getDescription, "NeuronDevice_getDescription");

    NLOAD_REQ(Model_create, "NeuronModel_create");
    NLOAD_REQ(Model_free, "NeuronModel_free");
    NLOAD_REQ(Model_addOperand, "NeuronModel_addOperand");
    NLOAD_REQ(Model_setOperandValue, "NeuronModel_setOperandValue");
    NLOAD_REQ(Model_addOperation, "NeuronModel_addOperation");
    NLOAD_REQ(Model_identifyInputsAndOutputs, "NeuronModel_identifyInputsAndOutputs");
    NLOAD_REQ(Model_finish, "NeuronModel_finish");
    NLOAD_OPT(Model_relaxComputationFloat32toFloat16, "NeuronModel_relaxComputationFloat32toFloat16");
    NLOAD_OPT(Model_getSupportedOperationsForDevices, "NeuronModel_getSupportedOperationsForDevices");
    NLOAD_OPT(Model_restoreFromCompiledNetwork, "NeuronModel_restoreFromCompiledNetwork");

    NLOAD_REQ(Compilation_create, "NeuronCompilation_create");
    NLOAD_REQ(Compilation_createForDevices, "NeuronCompilation_createForDevices");
    NLOAD_REQ(Compilation_setPreference, "NeuronCompilation_setPreference");
    NLOAD_OPT(Compilation_setPriority, "NeuronCompilation_setPriority");
    NLOAD_OPT(Compilation_setOptimizationString, "NeuronCompilation_setOptimizationString");
    NLOAD_OPT(Compilation_setL1MemorySizeKb, "NeuronCompilation_setL1MemorySizeKb");
    NLOAD_OPT(Compilation_setOptimizationHint, "NeuronCompilation_setOptimizationHint");
    NLOAD_REQ(Compilation_finish, "NeuronCompilation_finish");
    NLOAD_REQ(Compilation_free, "NeuronCompilation_free");
    NLOAD_OPT(Compilation_getCompiledNetworkSize, "NeuronCompilation_getCompiledNetworkSize");
    NLOAD_OPT(Compilation_storeCompiledNetwork, "NeuronCompilation_storeCompiledNetwork");

    NLOAD_REQ(Execution_create, "NeuronExecution_create");
    NLOAD_REQ(Execution_free, "NeuronExecution_free");
    NLOAD_REQ(Execution_setInput, "NeuronExecution_setInput");
    NLOAD_REQ(Execution_setOutput, "NeuronExecution_setOutput");
    NLOAD_OPT(Execution_setInputFromMemory, "NeuronExecution_setInputFromMemory");
    NLOAD_OPT(Execution_setOutputFromMemory, "NeuronExecution_setOutputFromMemory");
    NLOAD_OPT(Execution_setPreference, "NeuronExecution_setPreference");
    NLOAD_OPT(Execution_setPriority, "NeuronExecution_setPriority");
    NLOAD_OPT(Execution_setBoostHint, "NeuronExecution_setBoostHint");
    NLOAD_REQ(Execution_compute, "NeuronExecution_compute");
    NLOAD_OPT(Execution_setReusable, "NeuronExecution_setReusable");

    NLOAD_OPT(Memory_createFromFd, "NeuronMemory_createFromFd");
    NLOAD_OPT(Memory_free, "NeuronMemory_free");

#undef NLOAD_REQ
#undef NLOAD_OPT

    api->getVersion(&api->version);
    api->getDeviceCount(&api->num_devices);
    if (api->num_devices > 8) api->num_devices = 8;
    for (uint32_t i = 0; i < api->num_devices; i++) {
        if (api->getDevice(i, &api->devices[i]) == 0 &&
            api->Device_getName(api->devices[i], &api->device_names[i]) == 0) {
            if (api->device_names[i] && strstr(api->device_names[i], "mdla")) {
                api->mdla = api->devices[i];
                api->mdla_name = api->device_names[i];
            }
        }
    }
    snprintf(api->mdla_tag, sizeof(api->mdla_tag), "mdla_n%u_%u", api->version.major, api->version.minor);
    if (api->mdla && api->Device_getDescription) {
        const char *desc = NULL;
        if (api->Device_getDescription(api->mdla, &desc) == 0 && desc && desc[0]) {
            api->mdla_desc = desc;
            char tmp[32];
            size_t n = 0;
            for (const char *p = desc; *p && n + 1 < sizeof(tmp); p++) {
                char c = *p;
                if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) tmp[n++] = c;
            }
            if (n > 0) {
                tmp[n] = '\0';
                memcpy(api->mdla_tag, tmp, n + 1);
            }
        }
    }
    return 0;
}
