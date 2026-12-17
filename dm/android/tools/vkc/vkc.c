// vkc: compile SPIR-V compute modules into pipelines with the device's own Vulkan driver, each in a process of its own, and report each one's compile time and result.
// What it answers: whether a driver's compiler takes a module and how long it takes, apart from the game (no other compile at the same time, no pipeline cache, a heap
// of its own: Qualcomm's compiler fails or crashes on some modules only when others compile beside it, scudo's size-class regions full). An agents' tool; build and run:
//   dm/android/tools/vkc/build.sh            (the NDK's clang; writes dm/android/tools/vkc/vkc, which git ignores)
//   adb push vkc /data/local/tmp/ && adb shell /data/local/tmp/vkc [-j N] [-r N] file.spv ...
// One line per module and run: <file> <bytes> <ms> <result>, the result VK_SUCCESS, the VkResult's number, or "signal N" when the compile crashed the process.
// The layout is read from the module (OpDecorate DescriptorSet / Binding on its variables, the descriptor type from the variable's type; a runtime array counts 64), with a
// push constant range of the device's largest size; every feature the device has of Vulkan 1.1-1.3 is enabled, and the extensions the translated modules use.
// -j N: N modules compiled at once (each in its own process), to see what compiles beside each other do; -r N: each module N times; -s: also each pipeline's executable
// statistics (VK_KHR_pipeline_executable_properties: register footprints, ALU fiber occupancy, instruction counts on Qualcomm), one line per executable after the result;
// -d: also the driver's internal representations of each executable (its disassembly where the driver gives one), written to <file>.ir<executable>.txt
#include <vulkan/vulkan.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static uint32_t *read_spv(const char *p, size_t *nw) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *w = malloc((size_t)n + 4); if (!w || fread(w, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(w); return NULL; }
    fclose(f); *nw = (size_t)n / 4; return w[0] == 0x07230203 ? w : (free(w), NULL);
}

// ---- reflection: the descriptor bindings of the module's variables ----
enum { MAXB = 256 };
typedef struct { uint32_t set, binding, count; VkDescriptorType type; } bind_t;
static int reflect(const uint32_t *w, size_t nw, bind_t *out, char *entry, size_t en) {
    uint32_t bound = w[3];
    uint32_t *op = calloc(bound, 4), *a1 = calloc(bound, 4), *a2 = calloc(bound, 4), *a3 = calloc(bound, 4), *set = malloc(bound * 4), *bnd = malloc(bound * 4), *blk = calloc(bound, 4);
    memset(set, 0xff, bound * 4); memset(bnd, 0xff, bound * 4);
    uint32_t *vars = malloc(bound * 4), nv = 0;
    strncpy(entry, "main", en);
    for (size_t i = 5; i < nw;) {
        uint32_t o = w[i] & 0xffff, c = w[i] >> 16; if (!c || i + c > nw) break;
        const uint32_t *x = w + i;
        switch (o) {
        case 15: if (x[1] == 5) strncpy(entry, (const char *)(x + 3), en - 1); break;   // OpEntryPoint GLCompute
        case 71: if (x[2] == 34) set[x[1]] = x[3]; else if (x[2] == 33) bnd[x[1]] = x[3]; else if (x[2] == 2) blk[x[1]] = 1; else if (x[2] == 3) blk[x[1]] = 2; break;   // DescriptorSet, Binding, Block, BufferBlock
        case 25: op[x[1]] = o; a1[x[1]] = x[3]; a2[x[1]] = x[8]; break;   // OpTypeImage: Dim, Sampled
        case 26: case 27: case 30: op[x[1]] = o; a1[x[1]] = x[2]; break;   // OpTypeSampler, OpTypeSampledImage (image), OpTypeStruct
        case 28: op[x[1]] = o; a1[x[1]] = x[2]; a2[x[1]] = x[3]; break;   // OpTypeArray: element, length
        case 29: op[x[1]] = o; a1[x[1]] = x[2]; break;   // OpTypeRuntimeArray
        case 32: op[x[1]] = o; a1[x[1]] = x[2]; a2[x[1]] = x[3]; break;   // OpTypePointer: storage class, pointee
        case 43: op[x[2]] = o; a1[x[2]] = c > 3 ? x[3] : 0; break;   // OpConstant
        case 59: op[x[2]] = o; a1[x[2]] = x[1]; a3[x[2]] = x[3]; vars[nv++] = x[2]; break;   // OpVariable: its pointer type, storage class
        }
        i += c;
    }
    int n = 0;
    for (uint32_t k = 0; k < nv && n < MAXB; k++) {
        uint32_t v = vars[k], sc = a3[v]; if (set[v] == 0xffffffff || bnd[v] == 0xffffffff) continue;
        uint32_t t = a2[a1[v]], cnt = 1;   // the pointee
        while (op[t] == 28 || op[t] == 29) { cnt *= op[t] == 28 ? (op[a2[t]] == 43 ? a1[a2[t]] : 1) : 64; t = a1[t]; }
        VkDescriptorType dt;
        if (sc == 12) dt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (sc == 2) dt = blk[t] == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (sc == 0) {
            if (op[t] == 26) dt = VK_DESCRIPTOR_TYPE_SAMPLER;
            else if (op[t] == 27) dt = a1[a1[t]] == 5 ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            else if (op[t] == 25) dt = a1[t] == 5 ? (a2[t] == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
                                                  : (a2[t] == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            else continue;
        } else continue;
        out[n++] = (bind_t){set[v], bnd[v], cnt, dt};
    }
    free(op); free(a1); free(a2); free(a3); free(set); free(bnd); free(blk); free(vars);
    return n;
}

// ---- one module, one compile ----
static const char *want_ext[] = {"VK_KHR_shader_float16_int8", "VK_KHR_8bit_storage", "VK_KHR_16bit_storage", "VK_KHR_buffer_device_address", "VK_EXT_subgroup_size_control",
    "VK_KHR_shader_subgroup_extended_types", "VK_KHR_shader_non_semantic_info", "VK_EXT_descriptor_indexing", "VK_KHR_variable_pointers", "VK_KHR_shader_float_controls",
    "VK_KHR_shader_atomic_int64", "VK_EXT_shader_atomic_float", "VK_KHR_vulkan_memory_model", "VK_KHR_storage_buffer_storage_class", "VK_EXT_scalar_block_layout",
    "VK_KHR_shader_integer_dot_product", "VK_EXT_robustness2", "VK_KHR_maintenance4", "VK_KHR_shader_subgroup_uniform_control_flow"};
static int g_stats, g_ir;
static int compile_one(const char *path, int quiet) {
    size_t nw = 0; uint32_t *w = read_spv(path, &nw);
    if (!w) { printf("%s - - unreadable\n", path); return 2; }
    VkApplicationInfo ai = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai};
    VkInstance inst; if (vkCreateInstance(&ic, NULL, &inst)) { printf("%s - - no instance\n", path); return 2; }
    uint32_t np = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(inst, &np, &pd);
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = pp.apiVersion >= VK_API_VERSION_1_3 ? &f13 : NULL};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    f2.features.robustBufferAccess = VK_TRUE;   // as the replay: robust access on where the device has it (gfx_vk.c)
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, NULL);
    VkExtensionProperties *ep = calloc(ne, sizeof *ep); vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, ep);
    const char *ext[32]; uint32_t nx = 0;
    for (size_t k = 0; k < sizeof want_ext / sizeof *want_ext; k++) for (uint32_t j = 0; j < ne; j++) if (!strcmp(ep[j].extensionName, want_ext[k])) { ext[nx++] = want_ext[k]; break; }
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, .pipelineExecutableInfo = VK_TRUE};
    int stats = 0;
    if (g_stats || g_ir) for (uint32_t j = 0; j < ne; j++) if (!strcmp(ep[j].extensionName, "VK_KHR_pipeline_executable_properties")) { ext[nx++] = ep[j].extensionName; pef.pNext = f2.pNext; f2.pNext = &pef; stats = 1; break; }
    float pri = 1; VkDeviceQueueCreateInfo qc = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &pri};
    VkDeviceCreateInfo dc = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qc, .enabledExtensionCount = nx, .ppEnabledExtensionNames = ext};
    VkDevice dev; VkResult r = vkCreateDevice(pd, &dc, NULL, &dev);
    if (r) { printf("%s - - device %d\n", path, r); return 2; }
    if (!quiet) fprintf(stderr, "vkc: %s, driver %u.%u.%u, %u extensions enabled\n", pp.deviceName, VK_API_VERSION_MAJOR(pp.driverVersion), VK_API_VERSION_MINOR(pp.driverVersion), VK_API_VERSION_PATCH(pp.driverVersion), nx);
    bind_t b[MAXB]; char entry[64] = {0}; int nb = reflect(w, nw, b, entry, sizeof entry);
    uint32_t maxset = 0; for (int i = 0; i < nb; i++) if (b[i].set + 1 > maxset) maxset = b[i].set + 1;
    VkDescriptorSetLayout dsl[16];
    for (uint32_t s = 0; s < maxset && s < 16; s++) {
        VkDescriptorSetLayoutBinding lb[MAXB]; uint32_t n = 0;
        for (int i = 0; i < nb; i++) if (b[i].set == s) lb[n++] = (VkDescriptorSetLayoutBinding){b[i].binding, b[i].type, b[i].count, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = n, .pBindings = lb};
        if (vkCreateDescriptorSetLayout(dev, &lc, NULL, &dsl[s])) { printf("%s - - layout of set %u\n", path, s); return 2; }
    }
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pp.limits.maxPushConstantsSize};
    VkPipelineLayoutCreateInfo plc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = maxset, .pSetLayouts = dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &plc, NULL, &pl);
    VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nw * 4, .pCode = w};
    VkShaderModule m; double t0 = now_ms(); r = vkCreateShaderModule(dev, &mc, NULL, &m);
    if (r) { printf("%s %zu %.1f module %d\n", path, nw * 4, now_ms() - t0, r); return 1; }
    VkComputePipelineCreateInfo cc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .flags = stats ? (g_stats ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0) | (g_ir ? VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR : 0) : 0,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = entry}};
    VkPipeline p = VK_NULL_HANDLE; t0 = now_ms(); r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cc, NULL, &p); double ms = now_ms() - t0;
    if (r == VK_SUCCESS) printf("%s %zu %.1f VK_SUCCESS\n", path, nw * 4, ms); else printf("%s %zu %.1f %d\n", path, nw * 4, ms, r);
    if (p && stats) {
        PFN_vkGetPipelineExecutablePropertiesKHR gp = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR");
        PFN_vkGetPipelineExecutableStatisticsKHR gs = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR");
        VkPipelineInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p};
        uint32_t nexe = 0; if (gp && gs) gp(dev, &pi, &nexe, NULL);
        for (uint32_t e = 0; e < nexe && e < 8; e++) {
            VkPipelineExecutablePropertiesKHR xp[8]; for (uint32_t k = 0; k < 8; k++) xp[k] = (VkPipelineExecutablePropertiesKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
            uint32_t nn = nexe < 8 ? nexe : 8; gp(dev, &pi, &nn, xp);
            VkPipelineExecutableInfoKHR ei = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = p, .executableIndex = e};
            uint32_t ns = 0; gs(dev, &ei, &ns, NULL);
            VkPipelineExecutableStatisticKHR *st = calloc(ns ? ns : 1, sizeof *st); for (uint32_t k = 0; k < ns; k++) st[k].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            gs(dev, &ei, &ns, st);
            if (g_ir) {
                PFN_vkGetPipelineExecutableInternalRepresentationsKHR gr = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableInternalRepresentationsKHR");
                uint32_t nr = 0; if (gr) gr(dev, &ei, &nr, NULL);
                VkPipelineExecutableInternalRepresentationKHR *ir = calloc(nr ? nr : 1, sizeof *ir);
                for (uint32_t k = 0; k < nr; k++) ir[k].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
                if (nr) gr(dev, &ei, &nr, ir);
                for (uint32_t k = 0; k < nr; k++) { ir[k].pData = ir[k].dataSize ? malloc(ir[k].dataSize) : NULL; }
                if (nr) gr(dev, &ei, &nr, ir);
                char fn[1024]; snprintf(fn, sizeof fn, "%s.ir%u.txt", path, e); FILE *f = fopen(fn, "w");
                for (uint32_t k = 0; k < nr && f; k++) {
                    fprintf(f, "==== %s: %s (%s, %zu bytes)\n", ir[k].name, ir[k].description, ir[k].isText ? "text" : "binary", ir[k].dataSize);
                    if (ir[k].isText && ir[k].pData) fwrite(ir[k].pData, 1, strnlen(ir[k].pData, ir[k].dataSize), f);
                    else if (ir[k].pData) { char bn[1100]; snprintf(bn, sizeof bn, "%s.ir%u.%u.bin", path, e, k); FILE *b = fopen(bn, "wb"); if (b) { fwrite(ir[k].pData, 1, ir[k].dataSize, b); fclose(b); } }
                    fprintf(f, "\n");
                }
                if (f) fclose(f);
                printf("%s ir %u: %u representation(s) in %s\n", path, e, nr, fn);
                for (uint32_t k = 0; k < nr; k++) free(ir[k].pData);
                free(ir);
            }
            if (!g_stats) { free(st); continue; }
            printf("%s stats %s (subgroup %u):", path, xp[e].name, xp[e].subgroupSize);
            for (uint32_t k = 0; k < ns; k++) {
                if (st[k].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR) printf(" %s=%u;", st[k].name, st[k].value.b32);
                else if (st[k].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) printf(" %s=%lld;", st[k].name, (long long)st[k].value.i64);
                else if (st[k].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) printf(" %s=%llu;", st[k].name, (unsigned long long)st[k].value.u64);
                else printf(" %s=%g;", st[k].name, st[k].value.f64);
            }
            printf("\n"); free(st);
        }
    }
    fflush(stdout);
    if (p) vkDestroyPipeline(dev, p, NULL);
    vkDestroyShaderModule(dev, m, NULL); vkDestroyPipelineLayout(dev, pl, NULL);
    for (uint32_t s = 0; s < maxset && s < 16; s++) vkDestroyDescriptorSetLayout(dev, dsl[s], NULL);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL); free(w); free(ep);
    return r == VK_SUCCESS ? 0 : 1;
}

int main(int argc, char **argv) {
    int jobs = 1, reps = 1, first = 1;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "-j") && first + 1 < argc) jobs = atoi(argv[++first]);
        else if (!strcmp(argv[first], "-r") && first + 1 < argc) reps = atoi(argv[++first]);
        else if (!strcmp(argv[first], "-s")) g_stats = 1;
        else if (!strcmp(argv[first], "-d")) g_ir = 1;
        else { fprintf(stderr, "usage: vkc [-j N] [-r N] [-s] [-d] file.spv ...\n"); return 2; }
    }
    if (jobs < 1) jobs = 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    int running = 0, quiet = 0;
    char **names = calloc((size_t)jobs * 4 + 64, sizeof *names); pid_t *pids = calloc((size_t)jobs * 4 + 64, sizeof *pids);
    for (int rep = 0; rep < reps; rep++) for (int i = first; i < argc; i++) {
        while (running >= jobs) {
            int st; pid_t d = wait(&st); if (d < 0) break; running--;
            for (int k = 0; k < jobs * 4 + 64; k++) if (pids[k] == d) { if (WIFSIGNALED(st)) printf("%s - - signal %d\n", names[k], WTERMSIG(st)); pids[k] = 0; break; }
        }
        pid_t c = fork();
        if (c == 0) _exit(compile_one(argv[i], quiet));
        quiet = 1; running++;
        for (int k = 0; k < jobs * 4 + 64; k++) if (!pids[k]) { pids[k] = c; names[k] = argv[i]; break; }
    }
    while (running > 0) { int st; pid_t d = wait(&st); if (d < 0) break; running--;
        for (int k = 0; k < jobs * 4 + 64; k++) if (pids[k] == d) { if (WIFSIGNALED(st)) printf("%s - - signal %d\n", names[k], WTERMSIG(st)); pids[k] = 0; break; } }
    return 0;
}
