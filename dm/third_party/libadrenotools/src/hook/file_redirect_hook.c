// SPDX-License-Identifier: BSD-2-Clause
// Copyright © 2021 Billy Laws

#include "hook_impl.h"

__attribute__((visibility("default"))) FILE *fopen(const char *filename, const char *mode) {
	return hook_fopen(filename, mode);
}
