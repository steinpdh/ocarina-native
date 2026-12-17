# Unit tests of the NVN layer's CPU parts on the Mac: make GAME=<base game title ID> run compiles and runs them (seconds). The Metal tests went with the Mac and iOS
# players (2026-12-16); the NVN interface layer's own test (t_nvn.c) runs on the phone against the Vulkan replay, gfx_vk.c (dm/android/CMakeLists.txt, DM_TESTS).
ifeq ($(strip $(GAME)),)
ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),run)),)
$(error GAME is not set: make GAME=<base game title ID>: $(shell python3 ../../games/game.py list | awk -F'\t' '{printf "%s (%s)  ", $$1, $$3}'))
endif
endif
GAME_H = ../../host/gen/$(GAME)/game_profile.h
CFLAGS=-O1 -g -Wall -Wno-unused-function -I../nvn/include -I$(dir $(GAME_H))
.DEFAULT_GOAL := run
$(GAME_H):
	$(MAKE) -C ../../host game_profile GAME=$(GAME)
# The run list: every t_*.c and t_*.m but those in NOT_RUN. `make run` builds them all (in parallel with -j), then runs them one after another, each through its check_
# target: ./t_x by default, with the environment its RUN_ENV gives it, or a check_t_x recipe of its own when it runs several ways. A new test needs its source and its
# build rule; no list to add it to. NOT_RUN: t_host_stubs (weak stubs of the host that the phone's t_nvn links) and t_nvn (built and run on the phone)
NOT_RUN = t_host_stubs t_nvn
RUN_TESTS = $(filter-out $(NOT_RUN),$(basename $(sort $(wildcard t_*.c t_*.m))))
check_t_%: t_%
	$(RUN_ENV) ./$<
.PHONY: run
run: $(RUN_TESTS)
	@$(MAKE) --no-print-directory -j1 $(addprefix check_,$(RUN_TESTS))
# Host crash.c is linked in as well: the write-protect unit tests go through the same page-fault hook as production
t_dirty_slots: t_dirty_slots.c ../nvn/nvn_dirty.c ../../host/crash.c ../nvn/nvn_dirty.h $(GAME_H)
	clang $(CFLAGS) -o $@ t_dirty_slots.c ../../host/crash.c ../nvn/nvn_dirty.c
t_dirty_race: t_dirty_race.c ../nvn/nvn_dirty.c ../../host/crash.c ../nvn/nvn_dirty.h $(GAME_H)
	clang $(CFLAGS) -o $@ t_dirty_race.c ../../host/crash.c
t_dirty_retire_race: t_dirty_retire_race.c ../nvn/nvn_dirty.c ../../host/crash.c ../nvn/nvn_dirty.h $(GAME_H)
	clang $(CFLAGS) -o $@ t_dirty_retire_race.c ../../host/crash.c
t_sparse_layout: t_sparse_layout.c ../nvn/nvn_tex.c ../nvn/nvn_tex.h ../tex/nvn_deswizzle.c ../tex/nvn_deswizzle.h
	clang $(CFLAGS) -o $@ t_sparse_layout.c ../nvn/nvn_tex.c ../tex/nvn_deswizzle.c
t_tex_layout: t_tex_layout.c ../nvn/nvn_tex.c ../nvn/nvn_tex.h
	clang -O1 -Wall -o $@ t_tex_layout.c ../nvn/nvn_tex.c
t_hmap: t_hmap.c ../nvn/nvn_hmap.h
	clang -O1 -Wall -o $@ t_hmap.c
t_pace: t_pace.c ../nvn/nvn_pace.h
	clang -O1 -Wall -o $@ t_pace.c
t_timestamp: t_timestamp.c ../nvn/nvn_timestamp.h
	$(CC) -std=c11 -O2 -g -Wall -Wextra -Werror -o $@ $<
t_fstep: t_fstep.c ../nvn/nvn_fstep.h
	clang -O1 -Wall -o $@ t_fstep.c
t_capture: t_capture.c ../nvn/nvn_capture.c ../nvn/nvn_capture.h ../nvn/nvn_obj.h
	clang $(CFLAGS) -o $@ t_capture.c ../nvn/nvn_capture.c
clean:
	rm -rf $(RUN_TESTS) *.dSYM
.PHONY: clean
