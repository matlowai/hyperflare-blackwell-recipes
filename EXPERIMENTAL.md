# Experimental: Lightning-5M settings for the Qwen3.8 / Qwen4 recipe

**Not tested on this branch.** Off by default. It is here so that the work is not lost and others can look at it.

- `hyperflare_recipes/recipes/qwen38/lightning_5m.py`: the settings and their checks.
- `decoder.py`, `__init__.py`: `PreparedDecoder` takes the settings, checks them and stores them. It does nothing else with them yet.

The engine side is in the fork [matlowai/hyperflare-inference](https://github.com/matlowai/hyperflare-inference), see `KVDECK_FORK_CHANGES.md`. Written on December 17, 2026, on top of the upstream recipes of December 6.

To do: rebase on the current recipes, a test that an unset or disabled config changes nothing in the exported model, then a test with it switched on.
