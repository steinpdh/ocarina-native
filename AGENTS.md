# Notes for agents

- Read [CONTRIBUTING.md](CONTRIBUTING.md) first: where the code is, how to build and test it, and the rules a change keeps (the cause fixed, general before
  special, the game as made, no regressions). The app's screens and settings are in [docs/android.md](docs/android.md).
- The game's constants and tables form its profile, `dm/games/0400486024DEC000/`. Tools pick it with `DM_GAME=0400486024DEC000`, the Android build with
  `-DGAME=0400486024DEC000`.
- Game files, keys and anything extracted from them stay in a work folder outside the repository (`$OCN_WORK`, set by an untracked `local.env`). Nothing from
  the game or from Nintendo enters the repository; do not print key values. No GPU driver enters the repository or the app.
- Maintainers keep their notes outside the repository (`$OCN_NOTES` in `local.env`): the work log, a reference entry (symptom, cause, fix) for every finding and a
  symptom index. Where they are present, search `$OCN_NOTES/docs/agents/symptoms.md` for the text of a log line or what is seen before debugging, and write a
  new finding there as a reference entry. Their tools (driving a phone, traces, profiles, log digests) are in `$OCN_NOTES/workshop`, run from this
  checkout's root. Code comments and docs here say what the code does and why, with dates where useful, not who asked.
- The shader translation chain has one version, `DMSH_CHAIN` in `dm/gfx/nvn/dmsh_chain.h`, a hash over the chain's files (`dm/gfx/tools/dmsh_chain.py` lists them).
  The app stamps its pipeline cache with it, so changing a chain file makes every player's cache compile again: after changing one, run `dmsh_chain.py --header`
  and commit the header with the change (`dm/tools/tests/test_nsp_chain.py` fails on a stale one).
- Scripts a person runs live in `scripts/`; each runs from a terminal and exits non-zero on error. Tools only agents or other scripts call stay under `dm/`.
- Phones: change a shared phone only under `dm/android/tools/device_lock.py hold <serial>`, and check that the game is not running before a state change.
  Runs override settings with switches in `files/env.txt`, never by editing the app's `launcher.txt`. Install on a phone only with its owner's OK.
- Commit only when asked; never push unless asked.
