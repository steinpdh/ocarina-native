// SPIRV-Tools' optimizer and validator as calls in the packing process (libocn_spirv.so on the phone, libocn_spirv.dylib on the Mac for tests), in place of the
// spirv-opt and spirv-val programs: the phone's app may not start programs. dm/android/tools/spirv_lib.py calls it through ctypes.
//
// Each call does what the program does for the same command line, as SPIRV-Tools v2026.4's tools/opt/opt.cpp and tools/val/val.cpp do it, for the flags the
// tools pass (spv_android.py OPT_VS / OPT_PS, spv_npu_split.py OPT, spv_hmma.py valid): one Optimizer of SPIR-V 1.6's universal environment, --target-env=<env>,
// --preserve-bindings, --preserve-interface and --skip-validation as options, every other flag a pass flag given to RegisterPassesFromFlags, the validator
// with its default options. A flag the programs read as an option, which this file doesn't, is refused (-1), so it never differs from the program unnoticed.
// Messages are the programs' (CLIMessageConsumer: "error: line <n>: <message>").
// Several threads may call at once: each call has its own Optimizer or SpirvTools.
#include "spirv-tools/libspirv.hpp"
#include "spirv-tools/optimizer.hpp"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define OCN_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

// The options opt.cpp's ParseFlags reads that this file does not take: their effect would have to be copied here first
const char* const kOptionsRefused[] = {"-o", "-Oconfig=", "--print-all", "--preserve-spec-constants", "--time-report", "--relax-struct-store", "--max-id-bound=",
                                       "--validate-after-all", "--before-hlsl-legalization", "--relax-logical-pointer", "--relax-block-layout",
                                       "--scalar-block-layout", "--workgroup-scalar-block-layout", "--skip-block-layout", "--legalize-hlsl", "--version",
                                       "--help", "-h"};

struct Messages {
  std::string text;
  spvtools::MessageConsumer consumer() {
    return [this](spv_message_level_t level, const char*, const spv_position_t& pos, const char* message) {
      const char* kind = level == SPV_MSG_WARNING ? "warning" : level == SPV_MSG_INFO ? "info" : level <= SPV_MSG_ERROR ? "error" : nullptr;
      if (kind) text += std::string(kind) + ": line " + std::to_string(pos.index) + ": " + message + "\n";
    };
  }
  void copy(char* msg, size_t len) const {
    if (!msg || !len) return;
    size_t n = text.size() < len - 1 ? text.size() : len - 1;
    memcpy(msg, text.data(), n); msg[n] = 0;
  }
};

bool refused(const char* f) {
  for (const char* r : kOptionsRefused) {
    size_t n = strlen(r);
    if (r[n - 1] == '=' ? strncmp(f, r, n) == 0 : strcmp(f, r) == 0) return true;
  }
  return f[0] != '-' || f[1] == 0;   // a file name or "-": the call gives the module
}

}  // namespace

// The module in (words, as spirv-opt reads a binary file) optimized with flags (spirv-opt's command line without its file arguments).
// Returns 1 as spirv-opt's exit 0, with *out (free it with ocn_spirv_free) and *out_words set; 0 as its exit 1 (the optimizer or the validator before it failed),
// nothing in *out; -1 for a flag this file refuses or a --target-env value it can't read. msg gets the messages, cut to msg_len.
OCN_EXPORT int ocn_spirv_opt(const char* const* flags, int nflags, const uint32_t* in, size_t in_words, uint32_t** out, size_t* out_words, char* msg,
                             size_t msg_len) {
  Messages m;
  *out = nullptr; *out_words = 0;
  spvtools::Optimizer optimizer(SPV_ENV_UNIVERSAL_1_6);
  optimizer.SetMessageConsumer(m.consumer());
  spvtools::ValidatorOptions validator_options;
  spvtools::OptimizerOptions optimizer_options;
  std::vector<std::string> pass_flags;
  bool preserve_interface = false;
  for (int i = 0; i < nflags; i++) {
    const char* f = flags[i];
    if (strncmp(f, "--target-env=", 13) == 0) {
      spv_target_env env;
      if (!spvParseTargetEnv(f + 13, &env)) { m.text += "error: Invalid value passed to --target-env\n"; m.copy(msg, msg_len); return -1; }
      optimizer.SetTargetEnv(env);
    } else if (strcmp(f, "--skip-validation") == 0) {
      optimizer_options.set_run_validator(false);
    } else if (strcmp(f, "--preserve-bindings") == 0) {
      optimizer_options.set_preserve_bindings(true);
    } else if (strcmp(f, "--preserve-interface") == 0) {
      preserve_interface = true;
    } else if (refused(f)) {
      m.text += std::string("error: ocn_spirv_opt doesn't take ") + f + "\n"; m.copy(msg, msg_len); return -1;
    } else {
      pass_flags.push_back(f);   // spirv-opt's CanonicalizeFlag changes only the "--flag value" form of a few passes; the tools pass none
    }
  }
  if (!optimizer.RegisterPassesFromFlags(pass_flags, preserve_interface)) { m.copy(msg, msg_len); return -1; }
  optimizer_options.set_validator_options(validator_options);
  std::vector<uint32_t> binary(in, in + in_words);
  bool ok = optimizer.Run(binary.data(), binary.size(), &binary, optimizer_options);
  m.copy(msg, msg_len);
  if (!ok) return 0;
  *out = static_cast<uint32_t*>(malloc(binary.size() * sizeof(uint32_t) + 1));
  if (!*out) return 0;
  memcpy(*out, binary.data(), binary.size() * sizeof(uint32_t));
  *out_words = binary.size();
  return 1;
}

// The module in validated as spirv-val --target-env <env> validates a file. Returns 1 valid, 0 not (msg: spirv-val's error lines), -1 an env it can't read.
OCN_EXPORT int ocn_spirv_val(const char* env, const uint32_t* in, size_t in_words, char* msg, size_t msg_len) {
  Messages m;
  spv_target_env target_env;
  if (!spvParseTargetEnv(env, &target_env)) { m.text = std::string("error: --target-env ") + env + " is not valid\n"; m.copy(msg, msg_len); return -1; }
  spvtools::SpirvTools tools(target_env);
  tools.SetMessageConsumer(m.consumer());
  spvtools::ValidatorOptions options;
  bool ok = tools.Validate(in, in_words, options);
  m.copy(msg, msg_len);
  return ok ? 1 : 0;
}

OCN_EXPORT void ocn_spirv_free(void* p) { free(p); }

OCN_EXPORT const char* ocn_spirv_version() { return spvSoftwareVersionDetailsString(); }
