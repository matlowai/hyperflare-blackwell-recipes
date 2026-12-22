# Experimental: compile the FP8 KV writer of Mistral 5 ahead of time

**Not tested on this branch.** It is here so that the work is not lost and others can look at it.

`hyperflare_recipes/recipes/mistral5/attention.py` declares a compile job for the FP8 block-128 KV writer, so that it can be compiled during preparation and not at load time.

Written on December 17, 2026, on top of upstream commit `00f4875`.

To do: rebase on the current recipes, export once with and once without it, and compare load time and answers.
