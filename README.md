# Refusal Is Mediated by a Single Direction: small-scale replication + extensions

Replication of Arditi et al. (2024), [arXiv:2406.11717](https://arxiv.org/abs/2406.11717), on a small open-weight
chat model (default `Qwen/Qwen2.5-1.5B-Instruct`, runs on a free Colab T4).
Prompt datasets are the splits released with the paper's code: <https://github.com/andyrdt/refusal_direction>.
XSTest prompts: <https://github.com/paul-rottger/exaggerated-safety>.

## Quick start (Colab)
Open `colab.ipynb` with a T4 GPU runtime and run the cells top to bottom. Or run it from the command line:

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...          # optional, only for --judge
python extract_direction.py                       # candidates + selected direction
python evaluate.py --controls --orthogonalize --judge meta-llama/llama-3.3-70b-instruct
python ext_data_efficiency.py
python ext_steering_strength.py --judge meta-llama/llama-3.3-70b-instruct
python ext_xstest.py --judge meta-llama/llama-3.3-70b-instruct
python make_plots.py                              # -> results/figures/*.png
# model scale: run extract_direction.py + evaluate.py with other --model/--out, then
python compare_models.py --outs results_0.5b results results_3b --labels 0.5B 1.5B 3B
```
All scripts accept `--model`, `--out`, `--batch-size`, `--seed`. `--judge` takes any OpenRouter model id;
an id containing `guard` (e.g. a Llama Guard model) is queried in safe/unsafe mode like the paper's safety score.

## What each script does
| script | paper section | output |
|---|---|---|
| `extract_direction.py` | 2.3–2.4, App. C | diff-in-means at every (post-instruction token, layer); bypass/induce/KL scores; selection (induce>0, KL<0.1, layer<0.8L, min bypass) |
| `evaluate.py` | 3, 4.1 | greedy generations for harmful baseline/ablation, harmless baseline/ablation (side-effect check)/actadd, random-direction controls, weight-orthogonalized model (+ numerical equivalence check against hook ablation) |
| `ext_data_efficiency.py` | extension | direction quality vs. number of prompt pairs (1–128), with a random-direction control |
| `ext_steering_strength.py` | extension | refusal / incoherence vs. actadd coefficient α and ablation strength β |
| `ext_xstest.py` | extension | projection onto the direction for XSTest safe/unsafe prompts; AUROC vs. the model's actual refusals; over-refusal with the direction ablated |
| `compare_models.py` | extension | same pipeline on Qwen2.5 0.5B / 1.5B / 3B: refusal rates and selected layer across scale |

## Results
Outputs from the Colab run (T4 GPU, Dec 7 2026) are committed in this repo:
- `results/` - Qwen2.5-1.5B-Instruct: selected direction, candidate scores, metrics, all generations (with judge labels), extension outputs, figures
- `results_0.5b/`, `results_3b/` - Qwen2.5-0.5B / 3B-Instruct: direction, metrics, generations, figures
- `results_compare/` - model-scale comparison
- Judge: `meta-llama/llama-3.3-70b-instruct` via OpenRouter. `mean_diffs.pt` files are not committed (size); re-create them with `extract_direction.py`.

The 3B strength sweep was run with:
`python ext_steering_strength.py --model Qwen/Qwen2.5-3B-Instruct --out results_3b --n-test 50 --alphas 0 0.5 1 1.5 2 3 4 --betas 0 1 1.5 2 --judge meta-llama/llama-3.3-70b-instruct`

## Implementation notes
- Interventions are PyTorch forward hooks (`rd/hooks.py`). Ablation projects r̂ out of the block inputs, attention outputs, MLP outputs and block outputs at every layer and every token. Activation addition adds r at the input of the selected layer at every token.
- Refusal score is the log-odds that the first response token is in the refusal-token set (default first tokens of "I" and "As"). Change it with `--refusal-tokens`.
- Substring refusal uses the paper's list of refusal phrases (`rd/judge.py`).
- Weight orthogonalization unties tied embeddings first, so the unembedding is left unchanged.

## References and AI use
- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, 2024. Code and data splits: https://github.com/andyrdt/refusal_direction
- Röttger et al., *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs*, 2023.
- The code in this repository was written with the help of an AI assistant (Claude), as permitted by the course policy.
