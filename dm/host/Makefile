# What the Mac unit tests (dm/host/tests, dm/gfx/tests) build here: the game profile header. The host itself is built for Android
# (dm/android/CMakeLists.txt); the Mac and iOS players this Makefile once built went with the other games (2026-12-16).
# make GAME=<base game title ID> game_profile: required, there is no default game. Without GAME only clean passes.
ifeq ($(strip $(GAME)),)
ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),game_profile)),)
$(error GAME is not set: make GAME=<base game title ID>: $(shell python3 ../games/game.py list | awk -F'\t' '{printf "%s (%s)  ", $$1, $$3}'))
endif
endif
# A profile outside the repository (DM_GAMES_DIR, e.g. the NSP script's provisional profile) is reached through the symlink gen/<id>/profile: make cannot take paths with spaces.
ifneq ($(strip $(GAME)),)
GAME_DIR := $(if $(wildcard ../games/$(GAME)/game.tsv),../games/$(GAME),$(shell python3 ../games/game.py link $(GAME) gen/$(GAME)/profile >&2 && echo gen/$(GAME)/profile))
ifeq ($(GAME_DIR),)
$(error no game profile $(GAME) (neither in dm/games nor in DM_GAMES_DIR))
endif
endif
GAME_H = gen/$(GAME)/game_profile.h
.DEFAULT_GOAL := game_profile
.PHONY: game_profile
game_profile: $(GAME_H)
# Regenerated on every make (FORCE): game.py writes it only when it changes, so an unchanged header rebuilds no test
$(GAME_H): $(GAME_DIR)/game.tsv ../games/game.py FORCE
	@python3 ../games/game.py header $(GAME) $@
.PHONY: FORCE
FORCE:
clean:   # everything make generates here (gen/: the profile headers)
	rm -rf gen
.PHONY: clean
