// t_indq <comp.spv> [rounds] [spin] [ways] [p1,p2,p3,p4]: whether compute dispatches that run side by side, with no barrier between them, keep each one's private
// memory (scratch memory: a private array indexed at run time, or registers a large kernel spills) and shared memory, and run exactly their own workgroups. Each
// round: K buffers get their group counts written by a small dispatch on the GPU, a full barrier, then K dispatches of P pipelines in turn, each over its own buffer;
// the kernels' shared memory and private arrays (p1..p4 words; default 16, 512, 64, 1024) small and large in turn. Every workgroup fills its shared memory and its
// private array, runs a loop of a length that varies by workgroup, reads back both, and its first invocation writes its marker (dispatch << 20 | workgroup), the
// group count it sees (gl_NumWorkGroups.x) and the words read back wrong. Then every marker below each count is checked, and nothing past it. Three ways (ways: bits
// 0, 1, 2): indirect without barriers (as a mesh group records its task parts' mesh kernels, gfx_vk_meshemu.inc mg_emit), indirect with a full barrier after each,
// direct without barriers (as the game's runs of dispatches, vk_dispatch). Each kernel's scratch memory as the driver gives it (VK_KHR_pipeline_executable_properties).
// On Qualcomm's Adreno 830 driver 0x80320048 (0.800.72), direct without barriers, spin 64: private words read back wrong whenever two kernels that use scratch memory
// run beside each other (also 16,512,16,256 and 64,128,64,256, with a kernel without scratch between them; 1024 four times lost the device), none with the barriers,
// none in shared memory, none in kernels without scratch (cs_scratch_order, gfx_vk_pstats.inc). Exit 0 when every way asked for is right; test_cs_scratch.py builds
// and runs it on a device. The shader is t_indq.comp (glslc --target-env=vulkan1.1)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult r_ = (x); if (r_) { printf("%s = %d\n", #x, r_); return 1; } } while (0)
enum { K = 8, P = 4, MAXWG = 1024, HDR = 64, WORDS = HDR + 4 * MAXWG };
static const uint32_t SN[P + 1] = {32, 32, 7936, 64, 4096}; static uint32_t PN[P + 1] = {16, 16, 512, 64, 1024};   // each kernel's shared memory and private array in words: small and large in turn
static uint32_t rnd(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (argc > 5) { const char *e = argv[5]; for (int k = 1; k <= P && *e; k++) { PN[k] = (uint32_t)strtoul(e, (char **)&e, 10); if (*e == ',') e++; } }   // the kernels' private arrays, words
    int rounds = argc > 2 ? atoi(argv[2]) : 300, spinmax = argc > 3 ? atoi(argv[3]) : 4096, ways = argc > 4 ? atoi(argv[4]) : 7;   // (ways: bit 0, 1, 2 for each way below)
    FILE *f = fopen(argv[1], "rb"); if (!f) return 2;
    static uint32_t code[1 << 16]; size_t nb = fread(code, 1, sizeof code, f); fclose(f);
    VkApplicationInfo ai = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1};
    VkInstanceCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai};
    VkInstance in; CK(vkCreateInstance(&ic, NULL, &in));
    uint32_t n = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(in, &n, &pd);
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    printf("%s, driver %#x\n", pp.deviceName, pp.driverVersion);
    float pri = 1; VkDeviceQueueCreateInfo qc = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &pri};
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, NULL); VkExtensionProperties *ep = calloc(ne, sizeof *ep); vkEnumerateDeviceExtensionProperties(pd, NULL, &ne, ep);
    int pexe = 0; for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) pexe = 1;
    free(ep); printf("%s: %s\n", VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, pexe ? "yes" : "no");
    const char *exts[1] = {VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, .pipelineExecutableInfo = VK_TRUE};
    VkDeviceCreateInfo dc = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = pexe ? &pef : NULL, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qc, .enabledExtensionCount = pexe ? 1u : 0u,
                             .ppEnabledExtensionNames = exts};
    VkDevice d; CK(vkCreateDevice(pd, &dc, NULL, &d)); VkQueue q; vkGetDeviceQueue(d, 0, 0, &q);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkBuffer buf[K]; VkDeviceMemory bm[K]; uint32_t *map[K];
    for (int i = 0; i < K; i++) {   // separate buffers, as the arenas are
        VkBufferCreateInfo bc = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = WORDS * 4, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT};
        CK(vkCreateBuffer(d, &bc, NULL, &buf[i]));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(d, buf[i], &mr);
        uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ti = 0;
        while (!(mr.memoryTypeBits & (1u << ti)) || (mp.memoryTypes[ti].propertyFlags & want) != want) ti++;
        VkMemoryAllocateInfo ma = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = ti}; CK(vkAllocateMemory(d, &ma, NULL, &bm[i]));
        CK(vkBindBufferMemory(d, buf[i], bm[i], 0)); CK(vkMapMemory(d, bm[i], 0, WORDS * 4, 0, (void **)&map[i]));
    }
    VkDescriptorSetLayoutBinding lb = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dlc = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &lb}; VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(d, &dlc, NULL, &dl));
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(d, &lc, NULL, &pl));
    VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nb, .pCode = code}; VkShaderModule m; CK(vkCreateShaderModule(d, &mc, NULL, &m));
    VkPipeline pipe[P + 1];   // P kernels (specialization constant 0: the kernel's number, 1..P) and the count writer (0)
    for (uint32_t k = 0; k <= P; k++) {
        uint32_t sv[3] = {k, SN[k], PN[k]}; VkSpecializationMapEntry me[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}}; VkSpecializationInfo si = {3, me, 12, sv};
        VkComputePipelineCreateInfo cc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .flags = pexe ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                          .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main", .pSpecializationInfo = &si}, .layout = pl};
        CK(vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &cc, NULL, &pipe[k]));
        if (pexe && k) {   // what the driver says of each kernel: its scratch memory and registers (Qualcomm's names)
            PFN_vkGetPipelineExecutableStatisticsKHR gs = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(d, "vkGetPipelineExecutableStatisticsKHR");
            VkPipelineExecutableInfoKHR ei = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipe[k], .executableIndex = 0}; uint32_t ns = 0;
            if (gs && gs(d, &ei, &ns, NULL) == VK_SUCCESS && ns) { VkPipelineExecutableStatisticKHR st[64]; if (ns > 64) ns = 64;
                for (uint32_t j = 0; j < ns; j++) st[j] = (VkPipelineExecutableStatisticKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
                gs(d, &ei, &ns, st); printf("kernel %u (%u private words):", k, PN[k]);
                for (uint32_t j = 0; j < ns; j++) if (strstr(st[j].name, "cratch") || strstr(st[j].name, "egister")) printf(" %s=%llu", st[j].name, (unsigned long long)st[j].value.u64);
                printf("\n"); } }
    }
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, K};
    VkDescriptorPoolCreateInfo dpc = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = K, .poolSizeCount = 1, .pPoolSizes = &ps}; VkDescriptorPool dp; CK(vkCreateDescriptorPool(d, &dpc, NULL, &dp));
    VkDescriptorSet ds[K];
    for (int i = 0; i < K; i++) {
        VkDescriptorSetAllocateInfo dai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dl}; CK(vkAllocateDescriptorSets(d, &dai, &ds[i]));
        VkDescriptorBufferInfo bi = {buf[i], 0, WORDS * 4};
        VkWriteDescriptorSet wr = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds[i], .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi};
        vkUpdateDescriptorSets(d, 1, &wr, 0, NULL);
    }
    VkCommandPoolCreateInfo cpc = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}; VkCommandPool cp; CK(vkCreateCommandPool(d, &cpc, NULL, &cp));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .commandBufferCount = 1}; VkCommandBuffer c; CK(vkAllocateCommandBuffers(d, &ca, &c));
    VkMemoryBarrier full = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    static const char *const WAY[3] = {"indirect, no barriers", "indirect, a barrier after each", "direct, no barriers"};
    int fails = 0; uint32_t seed = 12345;
    for (int way = 0; way < 3; way++) { if (!(ways >> way & 1)) continue;
        long missing = 0, extra = 0, wrongn = 0, shared_bad = 0, priv_bad = 0, bad_rounds = 0, by_kernel[P + 1] = {0}, by_pos[K] = {0}; uint32_t first_bad[4] = {0};
        for (int r = 0; r < rounds; r++) {
            uint32_t cnt[K], spin[K];
            for (int i = 0; i < K; i++) { cnt[i] = 1 + rnd(&seed) % (r & 1 ? MAXWG : 64); spin[i] = rnd(&seed) % (uint32_t)(spinmax > 0 ? spinmax : 1); memset(map[i], 0xff, WORDS * 4); }
            CK(vkResetCommandBuffer(c, 0));
            VkCommandBufferBeginInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}; CK(vkBeginCommandBuffer(c, &cbi));
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[0]);   // the counts written on the GPU, as meshlaunch writes the launch lists'
            for (int i = 0; i < K; i++) { uint32_t pc[4] = {(uint32_t)i, 0, cnt[i], 0};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[i], 0, NULL); vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc); vkCmdDispatch(c, 1, 1, 1); }
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &full, 0, NULL, 0, NULL);
            for (int i = 0; i < K; i++) { uint32_t pc[4] = {(uint32_t)i, spin[i], 0, 0};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[1 + i % P]);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds[i], 0, NULL); vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
                if (way == 2) vkCmdDispatch(c, cnt[i], 1, 1); else vkCmdDispatchIndirect(c, buf[i], 0);
                if (way == 1) vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &full, 0, NULL, 0, NULL); }
            VkMemoryBarrier hb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
            CK(vkEndCommandBuffer(c));
            VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c}; CK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(q));
            int rb = 0;
            for (int i = 0; i < K; i++) {
                const uint32_t *mk = map[i] + HDR, *nw = map[i] + HDR + MAXWG, *sb = map[i] + HDR + 2 * MAXWG, *pb = map[i] + HDR + 3 * MAXWG;
                for (uint32_t w = 0; w < MAXWG; w++) {
                    int want = w < cnt[i];
                    if (want && mk[w] != ((uint32_t)i << 20 | w)) { missing++; rb = 1; if (!first_bad[0]) { first_bad[0] = 1; first_bad[1] = (uint32_t)i; first_bad[2] = w; first_bad[3] = mk[w]; } }
                    else if (!want && mk[w] != 0xffffffffu) { extra++; rb = 1; }
                    if (want && mk[w] == ((uint32_t)i << 20 | w) && nw[w] != cnt[i]) { wrongn++; rb = 1; }
                    if (want && mk[w] == ((uint32_t)i << 20 | w) && sb[w]) { shared_bad += sb[w]; rb = 1; }
                    if (want && mk[w] == ((uint32_t)i << 20 | w) && pb[w]) { priv_bad += pb[w]; by_kernel[1 + i % P]++; by_pos[i]++; rb = 1; }
                }
            }
            bad_rounds += rb;
        }
        printf("%s: %d rounds, %ld bad; workgroups missing %ld, extra %ld, with another group count %ld; words read wrong: shared %ld, private %ld", WAY[way], rounds, bad_rounds, missing, extra, wrongn, shared_bad, priv_bad);
        if (priv_bad) { printf("; workgroups with private words wrong by kernel"); for (int k = 1; k <= P; k++) printf(" %ld", by_kernel[k]); printf(", by place"); for (int i = 0; i < K; i++) printf(" %ld", by_pos[i]); }
        if (first_bad[0]) printf(" (first: dispatch %u workgroup %u held %#x)", first_bad[1], first_bad[2], first_bad[3]);
        printf("\n");
        fails += bad_rounds > 0;
    }
    return fails ? 1 : 0;
}
