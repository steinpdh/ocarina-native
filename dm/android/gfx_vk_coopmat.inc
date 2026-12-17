// The driver experiment (DM_VK_COOPMAT_TEST=1, env.txt, a diagnostic): whether VK_KHR_cooperative_matrix computes right on this GPU and driver, and how fast beside the
// same sum written as plain loops. Run once in vk_try, before the game's device is made, on a device of its own (the extension and its features enabled there only).
//   The sum, per workgroup: X = X * P + C, ITER times, in 16-bit floats (coopmat/cm.comp; the plain form coopmat/sc.comp with 16- and 32-bit arithmetic). X and C are
//   M x K per workgroup, P is K x K, a signed permutation, so every value stays a small integer, exact in a 16-bit float, and the CPU's integers are the reference.
//   Sizes and scope are the driver's first all-f16 combination with N = K (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR), 16 x 16 where it has it.
// The test records and submits its own command buffer on its own device, before the game's device exists: its calls go to the driver directly, not through the
// recorder's wrappers (gfx_vk_rec.inc, whose macros are in force here), which make them on the recorder thread with the game's device.
#pragma push_macro("vkCmdBindPipeline")
#undef vkCmdBindPipeline
#pragma push_macro("vkCmdBindDescriptorSets")
#undef vkCmdBindDescriptorSets
#pragma push_macro("vkCmdDispatch")
#undef vkCmdDispatch
#pragma push_macro("vkCmdDispatchBase")
#undef vkCmdDispatchBase
#pragma push_macro("vkUpdateDescriptorSets")
#undef vkUpdateDescriptorSets
#pragma push_macro("vkBeginCommandBuffer")
#undef vkBeginCommandBuffer
#pragma push_macro("vkEndCommandBuffer")
#undef vkEndCommandBuffer
#include "coopmat/cm_spv.h"   // cm_subgroup_spv, cm_workgroup_spv, sc16_spv, sc32_spv (coopmat/build.sh)

static uint16_t cmt_half(int v) {   // a small integer as a 16-bit float (|v| < 2048: exact)
    if (!v) return 0;
    unsigned a = (unsigned)(v < 0 ? -v : v); int e = 31 - __builtin_clz(a);
    return (uint16_t)((v < 0 ? 0x8000 : 0) | ((e + 15) << 10) | ((a << (10 - e)) & 0x3ff));
}
static int cmt_int(uint16_t h) {   // back, INT32_MIN when it is not an integer
    int e = (h >> 10) & 31; unsigned m = h & 0x3ff;
    if (!e) return m ? INT32_MIN : 0;
    if (e == 31 || e < 15) return INT32_MIN;
    e -= 15; unsigned v = 0x400 | m;
    if (e >= 10) v <<= e - 10; else { if (v & ((1u << (10 - e)) - 1)) return INT32_MIN; v >>= 10 - e; }
    return h & 0x8000 ? -(int)v : (int)v;
}
static double cmt_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }

typedef struct { VkBuffer b; VkDeviceMemory m; void *p; } cmt_buf_t;
static int cmt_buffer(VkDevice d, VkDeviceSize size, cmt_buf_t *o) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(d, &bi, NULL, &o->b) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(d, o->b, &mr);
    uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ti = UINT32_MAX;
    for (uint32_t i = 0; i < g_vk.mp.memoryTypeCount; i++) if ((mr.memoryTypeBits >> i & 1) && (g_vk.mp.memoryTypes[i].propertyFlags & want) == want) { ti = i; break; }
    if (ti == UINT32_MAX) return 0;
    VkMemoryAllocateInfo ma = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = ti};
    return vkAllocateMemory(d, &ma, NULL, &o->m) == VK_SUCCESS && vkBindBufferMemory(d, o->b, o->m, 0) == VK_SUCCESS && vkMapMemory(d, o->m, 0, size, 0, &o->p) == VK_SUCCESS;
}

static void coopmat_test(const VkExtensionProperties *de, uint32_t nd) {
    const char *e = getenv("DM_VK_COOPMAT_TEST"); if (!e || *e != '1') return;
    if (!has_ext(de, nd, "VK_KHR_cooperative_matrix")) { LOG("[vk] coopmat test: the driver does not list VK_KHR_cooperative_matrix"); return; }
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vk_driver_instance_fn(g_vk.inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    uint32_t nm = 0; if (!get || get(g_vk.pd, &nm, NULL) != VK_SUCCESS || !nm) { LOG("[RED] [vk] coopmat test: no cooperative matrix combinations"); return; }
    VkCooperativeMatrixPropertiesKHR *mp = calloc(nm, sizeof *mp); for (uint32_t i = 0; i < nm; i++) mp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    get(g_vk.pd, &nm, mp);
    int pick = -1;   // all f16, N = K; 16 x 16 x 16 first, else the largest M * K up to 64 a side
    const char *wm = getenv("DM_VK_COOPMAT_M"), *wk = getenv("DM_VK_COOPMAT_K"); uint32_t fm = wm ? (uint32_t)atoi(wm) : 16, fk = wk ? (uint32_t)atoi(wk) : 16;
    for (uint32_t i = 0; i < nm; i++) {
        const VkCooperativeMatrixPropertiesKHR *q = &mp[i];
        if (q->AType != VK_COMPONENT_TYPE_FLOAT16_KHR || q->BType != q->AType || q->CType != q->AType || q->ResultType != q->AType || q->NSize != q->KSize) continue;
        if (q->scope != VK_SCOPE_SUBGROUP_KHR && q->scope != VK_SCOPE_WORKGROUP_KHR) continue;
        if (q->MSize > 64 || q->KSize > 64) continue;
        if (q->MSize == fm && q->KSize == fk) { pick = (int)i; break; }
        if (pick < 0 || q->MSize * q->KSize > mp[pick].MSize * mp[pick].KSize) pick = (int)i;
    }
    if (pick < 0) { LOG("[RED] [vk] coopmat test: no all-f16 combination with N = K among the driver's %u", nm); free(mp); return; }
    uint32_t M = mp[pick].MSize, K = mp[pick].KSize; int subgroup = mp[pick].scope == VK_SCOPE_SUBGROUP_KHR; free(mp);

    // the device: the extension, and what the shaders need (16-bit floats in arithmetic and in storage buffers, the Vulkan memory model, full subgroups)
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ss = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    VkPhysicalDevice16BitStorageFeatures s16 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &ss};
    VkPhysicalDeviceShaderFloat16Int8Features f16 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &s16};
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, .pNext = &f16};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = &vmm};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &cf};
    int has_ss = has_ext(de, nd, "VK_EXT_subgroup_size_control"); if (!has_ss) s16.pNext = NULL;
    vkGetPhysicalDeviceFeatures2(g_vk.pd, &f2);
    LOG("[vk] coopmat test: M %u K %u scope %s; features cooperativeMatrix %d, vulkanMemoryModel %d, shaderFloat16 %d, storageBuffer16BitAccess %d, computeFullSubgroups %d, subgroup size %u",
        M, K, subgroup ? "subgroup" : "workgroup", (int)cf.cooperativeMatrix, (int)vmm.vulkanMemoryModel, (int)f16.shaderFloat16, (int)s16.storageBuffer16BitAccess,
        has_ss ? (int)ss.computeFullSubgroups : -1, g_sg_size);
    // DM_VK_COOPMAT_RSS=<n> (env.txt): the cooperative-matrix pipeline asks for that subgroup size (VK_EXT_subgroup_size_control), instead of the driver's default
    uint32_t rss = 0; { const char *wr = getenv("DM_VK_COOPMAT_RSS"); if (wr && has_ss) rss = (uint32_t)atoi(wr); }
    if (has_ss) {
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sp}; vkGetPhysicalDeviceProperties2(g_vk.pd, &p2);
        LOG("[vk] coopmat test: subgroup sizes %u to %u, at most %u subgroups in a compute workgroup, a required size in stages %#x, subgroupSizeControl %d; asking for %u (0: the default)",
            sp.minSubgroupSize, sp.maxSubgroupSize, sp.maxComputeWorkgroupSubgroups, (unsigned)sp.requiredSubgroupSizeStages, (int)ss.subgroupSizeControl, rss);
    }
    if (!cf.cooperativeMatrix || !vmm.vulkanMemoryModel || !f16.shaderFloat16 || !s16.storageBuffer16BitAccess) { LOG("[RED] [vk] coopmat test: a feature the shaders need is missing"); return; }
    cf.cooperativeMatrixRobustBufferAccess = 0; f2.features = (VkPhysicalDeviceFeatures){0}; f16.shaderInt8 = 0; s16.uniformAndStorageBuffer16BitAccess = 0; s16.storagePushConstant16 = 0; s16.storageInputOutput16 = 0;
    vmm.vulkanMemoryModelDeviceScope = 0; vmm.vulkanMemoryModelAvailabilityVisibilityChains = 0;
    const char *ext[8]; uint32_t ne = 0; ext[ne++] = "VK_KHR_cooperative_matrix";
    static const char *const opt[] = {"VK_KHR_vulkan_memory_model", "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage", "VK_KHR_storage_buffer_storage_class", "VK_EXT_subgroup_size_control"};
    for (size_t i = 0; i < sizeof opt / sizeof *opt; i++) if (has_ext(de, nd, opt[i])) ext[ne++] = opt[i];
    float prio = 1; VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g_vk.qf, .queueCount = 1, .pQueuePriorities = &prio};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .enabledExtensionCount = ne, .ppEnabledExtensionNames = ext};
    VkDevice d; VkResult r = vkCreateDevice(g_vk.pd, &di, NULL, &d);
    if (r != VK_SUCCESS) { LOG("[RED] [vk] coopmat test: no device with VK_KHR_cooperative_matrix (vkCreateDevice: %s)", vk_result_str(r)); return; }
    VkQueue q; vkGetDeviceQueue(d, g_vk.qf, 0, &q);

    // the data: G workgroups, each with its own X and C
    const char *wg = getenv("DM_VK_COOPMAT_GROUPS"), *wi = getenv("DM_VK_COOPMAT_ITER");
    uint32_t G = wg ? (uint32_t)atoi(wg) : 16384, ITER = wi ? (uint32_t)atoi(wi) : 16, per = M * K; size_t nx = (size_t)G * per;
    cmt_buf_t bx = {0}, bp = {0}, bc = {0};
    if (!cmt_buffer(d, nx * 2, &bx) || !cmt_buffer(d, (VkDeviceSize)K * K * 2, &bp) || !cmt_buffer(d, nx * 2, &bc)) { LOG("[RED] [vk] coopmat test: no buffers"); vkDestroyDevice(d, NULL); return; }
    int *x0 = malloc(nx * sizeof *x0), *ref = malloc(nx * sizeof *ref), *cc = malloc(nx * sizeof *cc), *src = malloc(K * sizeof *src), *sgn = malloc(K * sizeof *sgn);
    uint32_t seed = 12345;
#define CMT_RND() (seed = seed * 1664525u + 1013904223u, (int)(seed >> 16))
    for (size_t i = 0; i < nx; i++) { x0[i] = CMT_RND() % 7 - 3; cc[i] = CMT_RND() % 5 - 2; ((uint16_t *)bc.p)[i] = cmt_half(cc[i]); }
    // P: column j takes row src[j] with sign sgn[j]: (X * P)[i][j] = X[i][src[j]] * sgn[j]; P[src[j]][j] = sgn[j]
    for (uint32_t j = 0; j < K; j++) { src[j] = (int)((j * 5 + 3) % K); sgn[j] = j % 3 ? 1 : -1; }
    if (K % 5 == 0) for (uint32_t j = 0; j < K; j++) src[j] = (int)((j + 1) % K);
    memset(bp.p, 0, (size_t)K * K * 2);
    for (uint32_t j = 0; j < K; j++) ((uint16_t *)bp.p)[(uint32_t)src[j] * K + j] = cmt_half(sgn[j]);

    VkDescriptorSetLayoutBinding lb[3]; for (int i = 0; i < 3; i++) lb[i] = (VkDescriptorSetLayoutBinding){.binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = lb};
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(d, &li, NULL, &dsl);
    VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
    VkPipelineLayout pl; vkCreatePipelineLayout(d, &pli, NULL, &pl);
    VkDescriptorPoolSize psz = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3};
    VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &psz};
    VkDescriptorPool dp; vkCreateDescriptorPool(d, &dpi, NULL, &dp);
    VkDescriptorSetAllocateInfo dai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VkDescriptorSet ds; vkAllocateDescriptorSets(d, &dai, &ds);
    VkDescriptorBufferInfo bi[3] = {{bx.b, 0, VK_WHOLE_SIZE}, {bp.b, 0, VK_WHOLE_SIZE}, {bc.b, 0, VK_WHOLE_SIZE}}; VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = (uint32_t)i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(d, 3, w, 0, NULL);
    VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g_vk.qf};
    VkCommandPool cp; vkCreateCommandPool(d, &cpi, NULL, &cp);
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cb; vkAllocateCommandBuffers(d, &cai, &cb);
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(d, &fi, NULL, &fence);

    // each form: its pipeline (the time the driver takes to make it), one checked run from X0, then timed runs. The cooperative-matrix form also with one step, and with
    // fewer workgroups (which of them are wrong tells a fault of the dispatch from one of the sum)
    struct { const char *name; const uint32_t *code; size_t size; uint32_t local; int full; } form[] = {
        {subgroup ? "cooperative matrix (subgroup scope)" : "cooperative matrix (workgroup scope)", subgroup ? cm_subgroup_spv : cm_workgroup_spv,
         subgroup ? sizeof cm_subgroup_spv : sizeof cm_workgroup_spv, g_sg_size ? g_sg_size : 64, subgroup && has_ss && ss.computeFullSubgroups},
        {"plain loops, 16-bit floats", sc16_spv, sizeof sc16_spv, M, 0}, {"plain loops, 32-bit floats", sc32_spv, sizeof sc32_spv, M, 0}};
    { const char *wl = getenv("DM_VK_COOPMAT_LOCAL"); if (wl) form[0].local = (uint32_t)atoi(wl); }
    const struct { uint32_t g, iter, split; } var[] = {{G, ITER, 0}, {G, 1, 0}, {1024, ITER, 0}, {512, ITER, 0}, {256, ITER, 0}, {128, ITER, 0}, {96, ITER, 0}, {64, ITER, 0}, {8, ITER, 0}, {1, ITER, 0}, {1, 1, 0},
        {G, ITER, 64}, {G, ITER, 8}, {1024, ITER, 64}};   // split: in dispatches of that many workgroups (vkCmdDispatchBase), one after another in the same command buffer
    const uint16_t *xb = bx.p;
    for (size_t fi_ = 0; fi_ < sizeof form / sizeof *form; fi_++) for (size_t vi = 0; vi < (fi_ ? 1 : sizeof var / sizeof *var); vi++) {
        uint32_t Gv = var[vi].g < G ? var[vi].g : G, Iv = var[vi].iter, split = var[vi].split; size_t nxv = (size_t)Gv * per;
        if (vi && Gv == G && Iv == ITER && !split) continue;
        char how[48] = ""; if (split) snprintf(how, sizeof how, " in dispatches of %u", split);
        VkShaderModuleCreateInfo smi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = form[fi_].size, .pCode = form[fi_].code};
        VkShaderModule sm; r = vkCreateShaderModule(d, &smi, NULL, &sm);
        if (r != VK_SUCCESS) { LOG("[RED] [vk] coopmat test: %s: vkCreateShaderModule: %s", form[fi_].name, vk_result_str(r)); continue; }
        uint32_t sv[4] = {form[fi_].local, M, K, Iv};
        VkSpecializationMapEntry sme[4]; for (uint32_t i = 0; i < 4; i++) sme[i] = (VkSpecializationMapEntry){.constantID = i, .offset = i * 4, .size = 4};
        VkSpecializationInfo si = {.mapEntryCount = 4, .pMapEntries = sme, .dataSize = sizeof sv, .pData = sv};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rsi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, .requiredSubgroupSize = rss};
        VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl, .flags = split ? VK_PIPELINE_CREATE_DISPATCH_BASE : 0,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = !fi_ && rss ? &rsi : NULL, .flags = form[fi_].full ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT : 0,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main", .pSpecializationInfo = &si}};
        double t0 = cmt_now(); VkPipeline pipe = VK_NULL_HANDLE; r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, NULL, &pipe); double tc = cmt_now() - t0;
        if (r != VK_SUCCESS) { LOG("[RED] [vk] coopmat test: %s: vkCreateComputePipelines: %s", form[fi_].name, vk_result_str(r)); vkDestroyShaderModule(d, sm, NULL); continue; }
        double best = 1e30, sum = 0; int runs = 0, bad = 0, notint = 0; size_t first_bad = 0;
        for (int run = 0; run < 9; run++) {
            if (run < 2) for (size_t i = 0; i < nxv; i++) ((uint16_t *)bx.p)[i] = cmt_half(x0[i]);   // (the first run also warms the GPU's clock; the second is checked)
            VkCommandBufferBeginInfo bgi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            vkResetCommandBuffer(cb, 0); vkBeginCommandBuffer(cb, &bgi);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            if (!split) vkCmdDispatch(cb, Gv, 1, 1); else for (uint32_t b = 0; b < Gv; b += split) vkCmdDispatchBase(cb, b, 0, 0, Gv - b < split ? Gv - b : split, 1, 1);
            vkEndCommandBuffer(cb);
            VkSubmitInfo sbi = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            vkResetFences(d, 1, &fence); t0 = cmt_now(); r = vkQueueSubmit(q, 1, &sbi, fence);
            VkResult wr = r == VK_SUCCESS ? vkWaitForFences(d, 1, &fence, VK_TRUE, 20000000000ull) : r; double t = cmt_now() - t0;
            if (wr != VK_SUCCESS) { LOG("[RED] [vk] coopmat test: %s: run %d: %s", form[fi_].name, run, vk_result_str(wr)); bad = -1; break; }
            if (run == 1) {   // the reference: the steps on the CPU's integers
                memcpy(ref, x0, nxv * sizeof *ref);
                int *row = malloc(K * sizeof *row);
                for (uint32_t it = 0; it < Iv; it++) for (size_t g = 0; g < (size_t)Gv * M; g++) {
                    int *xr = ref + g * K; const int *cr = cc + g * K; memcpy(row, xr, K * sizeof *row);
                    for (uint32_t j = 0; j < K; j++) xr[j] = row[src[j]] * sgn[j] + cr[j];
                }
                free(row);
                for (size_t i = 0; i < nxv; i++) { int v = cmt_int(xb[i]); if (v == INT32_MIN) notint++; if (v != ref[i]) { if (!bad) first_bad = i; bad++; } }
                if (bad) {   // which workgroups, and in the first of them which rows and columns
                    size_t wg = 0, nan = 0, rs = SIZE_MAX, rl = 0; int nr = 0; char rng[200] = "", rowv[400] = "";
                    for (size_t g = 0; g <= Gv; g++) {
                        int wrong = 0;
                        if (g < Gv) for (uint32_t i = 0; i < per; i++) { uint16_t h = xb[g * per + i]; if (cmt_int(h) != ref[g * per + i]) wrong = 1; if ((h & 0x7c00) == 0x7c00) nan++; }
                        if (wrong) { wg++; if (rs == SIZE_MAX) rs = g; }
                        else if (rs != SIZE_MAX) { if (nr < 8 && rl < sizeof rng - 30) rl += (size_t)snprintf(rng + rl, sizeof rng - rl, "%s%zu-%zu", nr ? ", " : "", rs, g - 1); nr++; rs = SIZE_MAX; }
                    }
                    size_t fg = first_bad / per, fr = first_bad % per / K; uint64_t rows = 0, cols = 0;
                    for (uint32_t i = 0; i < per; i++) if (cmt_int(xb[fg * per + i]) != ref[fg * per + i]) { rows |= 1ull << (i / K % 64); cols |= 1ull << (i % K % 64); }
                    rl = 0; for (uint32_t j = 0; j < K && j < 16; j++) rl += (size_t)snprintf(rowv + rl, sizeof rowv - rl, " %#x/%d", xb[fg * per + fr * K + j], ref[fg * per + fr * K + j]);
                    LOG("[RED] [vk] coopmat test: %s, %u workgroups%s x %u steps: %zu workgroups wrong, in %d runs of them (%s%s); %zu values infinite or not numbers; in workgroup %zu "
                        "rows %#llx and columns %#llx are wrong (bit masks), its row %zu (the GPU's bits / the CPU's value):%s",
                        form[fi_].name, Gv, how, Iv, wg, nr, rng, nr > 8 ? ", ..." : "", nan, fg, (unsigned long long)rows, (unsigned long long)cols, fr, rowv);
                }
            }
            if (run >= 2) { if (t < best) best = t; sum += t; runs++; }
        }
        if (bad >= 0) {
            double mean = runs ? sum / runs : 0, mads = (double)Gv * Iv * M * K * K;   // multiply-adds per run
            LOG("[vk] coopmat test: %s: local size %u, pipeline made in %.1f ms; %u workgroups%s x %u steps of %ux%u * %ux%u + %ux%u: %s (%d of %zu values differ from the CPU's%s); "
                "%.2f ms a run (best %.2f, %d runs): %.1f million matrix steps/s, %.2f GFLOP/s",
                form[fi_].name, form[fi_].local, tc, Gv, how, Iv, M, K, K, K, M, K, bad ? "WRONG" : "right", bad, nxv, notint ? ", some not integers" : "",
                mean, best, runs, (double)Gv * Iv / best / 1e3, 2 * mads / best / 1e6);
        }
        vkDestroyPipeline(d, pipe, NULL); vkDestroyShaderModule(d, sm, NULL);
    }
#undef CMT_RND
    vkDeviceWaitIdle(d);
    vkDestroyFence(d, fence, NULL); vkDestroyCommandPool(d, cp, NULL); vkDestroyDescriptorPool(d, dp, NULL); vkDestroyPipelineLayout(d, pl, NULL); vkDestroyDescriptorSetLayout(d, dsl, NULL);
    cmt_buf_t *bs[3] = {&bx, &bp, &bc}; for (int i = 0; i < 3; i++) { vkUnmapMemory(d, bs[i]->m); vkDestroyBuffer(d, bs[i]->b, NULL); vkFreeMemory(d, bs[i]->m, NULL); }
    vkDestroyDevice(d, NULL);
    free(x0); free(ref); free(cc); free(src); free(sgn);
}
#pragma pop_macro("vkCmdBindPipeline")
#pragma pop_macro("vkCmdBindDescriptorSets")
#pragma pop_macro("vkCmdDispatch")
#pragma pop_macro("vkCmdDispatchBase")
#pragma pop_macro("vkUpdateDescriptorSets")
#pragma pop_macro("vkBeginCommandBuffer")
#pragma pop_macro("vkEndCommandBuffer")
