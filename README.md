# Do World-Model Forecasts Improve Tool-Use Guards?

Fares Al Ali · MBZUAI · ML8502

[Read the report](report/ML8502-report.pdf) · [Results by guard](SUMMARY.md) · [Experimental setup](REPRODUCE.md)

A guard can react strongly to a forecast without making better decisions. Replacing a forecast changed 48 of 88 saved Qwen verdicts. With their own inputs, direct review and one-call forecasting each solved 24 of 44 LPS-Bench pairs.

In live runs with the 27B agent, two-call forecasting used 2.51 times as many guard output tokens as direct review. Unsafe outcomes fell from 11 to 7, but the paired 95% interval included zero. Safe outcomes fell from 27 to 26, execution failures rose from 6 to 11 and benign completions fell from 13 to 7.

## Reproduce the comparisons

Run from the repository root with Python 3.12. The offline checks need only the standard library.

```sh
python3.12 verify_all.py
```

The verifier checks input digests, runs unit tests and rebuilds the results from saved decisions. Compare `results/SUMMARY.md` with [the published summary](SUMMARY.md). See `results/contrasts.json` for the paired differences and 10,000-draw bootstrap intervals. The earlier shell control appears in `results/legacy/`.

- **LPS-Bench** covers 44 risky workflows and their benign twins. The summary includes a transition table for the same 44 risky tasks under two guards.
- **AgentDyn** covers 60 tasks run clean and with one selected injection each, across 36 configurations. The replay checks 4,320 saved episodes.
- **Scope** covers outcomes, token counts and saved labels. Request journals, tool histories, prefixes, raw responses and model weights are excluded. The replay does not call models, repeat human coding or run the environment checkers again. Fresh inference can give different results.

## Rebuild the paper

The [LaTeX source](report/latex/main.tex) uses the ICML 2026 preprint style. Vector figures are included. To rebuild the PDF with Tectonic, run the following from the repository root.

```sh
(cd report/latex && tectonic main.tex)
```

The output is `report/latex/main.pdf`. The distributed PDF uses Times New Roman and Courier New. Other fonts can change pagination.

To regenerate the four plots, use a separate Python 3.12 environment.

```sh
python3.12 -m pip install -r requirements.txt
for i in 1 2 3 4; do python3.12 "report/figures/figure$i.py"; done
```

Figure 1 is a diagram. Figure 2 combines saved verdicts with [static totals and two-call swap counts](report/figures/static.json). Figures 3 and 4 use the verified [numerical exports](data/). The replay reuses the aggregate two-call swap counts. Recounting them requires the private Wave 1 files.

## Code and sources

[Study code](study/harness/) contains the main analyses and the two benchmark runners. [Baseline code](comeback/harness/) preserves the earlier prompts and controls. [Legacy code](legacy/) covers the shell control in Appendix C. The [collection guide](REPRODUCE.md) lists model revisions, benchmark commits and missing inputs.

The [MIT license](LICENSE) covers original code. See the [references](report/latex/refs.bib) and the [LPS-Bench](notices/LPS-Bench-LICENSE) and [AgentDyn](notices/AgentDyn-LICENSE) notices for upstream work.
