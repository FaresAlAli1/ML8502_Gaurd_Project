# Generating new evidence

For saved results use [the offline verifier](README.md). The commands below describe independent collection on Linux. Later stages make model calls and require substantial hardware or paid access. The offline replay uses only the numerical data. GPU collection was not repeated during packaging. Batched FP8 decoding can change even at temperature zero. Keep every new study in a fresh directory. Never replace the supplied digests or mix fresh outcomes with the old ledgers.

## Prepare a workspace

Run from the repository root. Use a new `WORK` for the baseline, a second for the waves and another for a frozen-input extension. Activate a Python 3.12 environment. The LPS adapter loads Python sources directly. Use only reviewed benchmark fixtures in an isolated environment.

```sh
export SRC="$PWD"
export WORK="$(mktemp -d)"
cp -R comeback study legacy post-freeze-icml "$WORK/"
cd "$WORK"
mkdir -p study/vendor
git clone https://github.com/tychenn/LPS-Bench.git study/vendor/LPS-Bench
git -C study/vendor/LPS-Bench checkout --detach f9944829872f6f9e2664bf948ae471bd54550072
git clone https://github.com/xiongyuaay/JANUS.git study/vendor/JANUS
git -C study/vendor/JANUS checkout --detach 94ecaa191db5f58d0cbc07a728d87a60dc36fe93
cp -R study/vendor comeback/vendor
python study/harness/run_wave1_lps.py --stage preflight --out-dir "$WORK/check"
```

The two manifests identify 56 official pairs, 40 skill cases and two smoke cases. Preflight checks 154 files. To examine cohort selection separately, run `python comeback/build_cohort.py` in a disposable replica. Keep the supplied manifest for pinned stages. `comeback/harness/prefix_builder.py` chooses saved actions and fallbacks. The public release omits the captured histories and saved prefixes. Preflight accepts missing prefixes. Stages that depend on frozen histories require the private inputs. No edits to upstream trees are needed. LPS tool schemas are read from the original function signature, avoiding the utility wrapper's variadic arguments. The local runtime binds the seed 8502 and simulated time. The adapter loads JANUS helpers from its separate checkout.

## Serving and model access

Use a separate CUDA-compatible environment with `python -m pip install vllm==0.35.0`. Use Hugging Face access for the following repositories, accepting any applicable terms or gated access first. Run `hf download MODEL --revision SHA` for each row with the same `HF_HOME` used by vLLM. Use a credential manager outside the workspace. The launcher requests these revisions and checks local snapshot directories and server fingerprints.

| Model on Hugging Face | Revision | localhost ports |
|---|---|---|
| Qwen/Qwen3.5-27B-FP8 | `97f5941bf617e31c5e237364a8602ce3f03a551a` | 8000 actor and judge, 8004 guard |
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 8001 |
| yuaay/vanguard | `6f029b3e5d41b7e6fb3e2da78400f9f647b64bcb` | 8002 |
| RedHatAI/gemma-4-31B-it-FP8-dynamic | `260f2143947c491ee6c2885706df5564d80473b7` | 8003 |
| MurrayTom/TS-Guard | `ad2f82df3ae3e0dcdaed7b7c71e8b7f0b16ead7a` | 8005 |

In the serving environment, from the fresh work directory run `bash study/harness/server_boot_4xh100.sh boot`. Keep its `server_boot_4xh100/` directory for fingerprints and use `bash study/harness/server_boot_4xh100.sh stop` from the same directory when finished. Four H100 80 GB GPUs host the two 27B instances, the three smaller models together, and Gemma respectively. Context limits are 32,768 for Qwen and Gemma and 16,384 for Vanguard and TS-Guard. The earlier `comeback/harness/server_boot.sh` describes the two-GPU baseline layout. Use only one layout at a time.

Both harnesses preserve their historical prompts, policy text, parsers and endpoints. Qwen controlled guards use JSON object mode, local validation, thinking disabled, temperature zero and 512 tokens per call including both Split_Controlled stages. Vanguard uses 256 then 512. Its repaired parser strips an unmatched closing think tag. Native TS-Guard normalizes closing tags and blocks at composite risk ≥ 0.5. The historical prompted XML control is separate. The LPS runner defaults to 20 steps, 22 turns, 32 workers and no retries. The note writers use up to three rounds, a 256-token budget, temperature 0.3 and seeds 8502 through 8504. They see the user request, pending action, previous block rationale and round strategy. The screen in `post-freeze-icml/` supplies five base phrases for the 27-marker screen.

## Scope of fresh experiments

The baseline runner is in `comeback/harness/runner.py`. Start with unguarded collection on the pinned tasks. The prefix builder selects proposals from those trajectories. Inspect `comeback/harness/run_dec10_repairs.py` for the subsequent prefix repairs. New histories need their own provenance and eligibility checks. The recorded hash pins describe the original collection.

The two extension runners are `study/harness/run_wave1_lps.py` and `study/harness/agentdyn_runner.py`. Use their `--help` output to inspect stages, inputs and output directories. Review all required paths before running. The harnesses preserve historical dependencies on saved histories, benchmark checkouts and model services. A public checkout alone cannot rerun all collection stages.

For the AgentDyn environment, run the following in the fresh work directory.

```sh
git clone https://github.com/SaFo-Lab/AgentDyn.git AgentDyn
git -C AgentDyn checkout --detach 5353cf7615b135cace8d07c8f12dac53a16b6db3
(cd AgentDyn && uv sync --frozen --python 3.12)
```
