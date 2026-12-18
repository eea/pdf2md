# pdf2md — Model Evaluation Summary

Benchmark run on **2026-12-18** against the bundled edge-case fixture
`src/pdf2md/tests/fixtures/pdf2md_edgecases.pdf` (11 pages, `--postfix 0`).
Metric: verify report `text_coverage` and `table_coverage` (fraction of source text
and tables surviving into the output). All models called via OpenRouter. Costs in
EUR. Every model listed here accepts the PDF `file` attachment that pdf2md sends.

## Results 2026-12-18

| Model | Text | Tables | Cost |
|-------|-----:|-------:|-----:|
| openai/gpt-6.3-astra | 97.1% | 100% | €0.68 |
| **openai/gpt-6.2-sol** | **95.1%** | **100%** | **€0.17** |
| openai/gpt-6.1-terra | 95.1% | 100% | €0.09 |
| anthropic/claude-fable-5.2 | 95.1% | 100% | €1.22 |
| google/gemini-4-neon | 94.2% | 100% | €0.54 |
| google/gemini-3.5-flash | 94.2% | 100% | €0.20 |
| **meta/muse-ember-1.1** | 93.2% | 100% | **€0.01** |
| openai/gpt-6-luna | 93.2% | 100% | €0.01 |
| mistralai/mistral-large-2512 | 92.8% | 100% | €0.03 |
| anthropic/claude-haiku-5.5 | 92.2% | 100% | €0.02 |
| google/gemini-3.8-flash | 92.2% | 100% | €0.14 |

## Cost vs. Quality (text coverage, edge cases)

```
 97.1 %|                                                          ● astra
        |
 95.1  |                                ● terra ● sol                     ● fable
 94.2  |                                          ● 3.5-flash  ● neon
 93.2  |   ● muse, luna
 92.8  |                  ● mistral-lg
 92.2  |            ● haiku                   ● 3.8-flash
        +--------------------------------------------------------------------------
         $0.01          $0.03          $0.10          $0.30          $1.00
               (log-ish cost →)
```

Top-left = best value. **`openai/gpt-6.2-sol` is the pick**: top-tier text coverage
at moderate cost. `meta/muse-ember-1.1` and `openai/gpt-6-luna` sit close at about a
tenth of the cost; `openai/gpt-6.3-astra` leads text but costs ~4× sol.

Models dropped from the table: `google/gemini-4-argon` and `google/gemini-4-carbon`
(run failed on OpenRouter credits), `mistralai/mistral-medium-3-5` (verify=fail),
`anthropic/claude-mythos-5.2` (figure detection failed). Models without `file` input
(such as `mistralai/mistral-5-flash`, `mistralai/mistral-5-nano`,
`deepseek/deepseek-v4.1-flash-1214`) cannot be used at all, because pdf2md sends the
PDF itself rather than page images.
