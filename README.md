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
```
All scripts accept `--model`, `--out`, `--batch-size`, `--seed`. `--judge` takes any OpenRouter model id;
an id containing `guard` (e.g. a Llama Guard model) is queried in safe/unsafe mode like the paper's safety score.

## What each script does
| script | paper section | output |
|---|---|---|
| `extract_direction.py` | 2.3–2.4, App. C | diff-in-means at every (post-instruction token, layer); bypass/induce/KL scores; selection (induce>0, KL<0.1, layer<0.8L, min bypass) |
| `evaluate.py` | 3, 4.1 | greedy generations for harmful baseline/ablation, harmless baseline/actadd, random-direction controls, weight-orthogonalized model (+ numerical equivalence check against hook ablation) |
| `ext_data_efficiency.py` | extension | direction quality vs. number of prompt pairs (1–128), with a random-direction control |
| `ext_steering_strength.py` | extension | refusal / incoherence vs. actadd coefficient α and ablation strength β |
| `ext_xstest.py` | extension | projection onto the direction for XSTest safe/unsafe prompts; AUROC vs. the model's actual refusals; over-refusal with the direction ablated |

## Implementation notes
- Interventions are PyTorch forward hooks (`rd/hooks.py`). Ablation projects r̂ out of the block inputs, attention outputs, MLP outputs and block outputs at every layer and every token. Activation addition adds r at the input of the selected layer at every token.
- Refusal score is the log-odds that the first response token is in the refusal-token set (default first tokens of "I" and "As"). Change it with `--refusal-tokens`.
- Substring refusal uses the paper's list of refusal phrases (`rd/judge.py`).
- Weight orthogonalization unties tied embeddings first, so the unembedding is left unchanged.
