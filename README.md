# SupplyChainAnalysis

Code for the paper **Mapping supplier and customer networks from SEC filings with a small open language model** (under review).

EGSM (Evidence-Grounded Supply chain Mapping) extracts customer and supplier relations from public filings with a small open language model, keeps the sentence that states each relation and merges company names into a graph. The repository contains the pipeline applied to SEC filings, its validation on the FIRE benchmark, and the scripts that produce the tables and figures of the paper.

## Structure

The code is split into independent modules. Each module has its own `requirements.txt` and is run in its own virtual environment.

| Module | Purpose |
|---|---|
| `SupplyChainAnalysis/DataPreparation` | Download, parse and index SEC filings |
| `SupplyChainAnalysis/ModelInference` | Extraction (`ee.py`, `rae.py`) and entity resolution on SEC filings |
| `SupplyChainAnalysis/DBToGraphConvertion` | Export of the extracted relations as a graph |
| `FIRE/DataPreparation` | Index the FIRE benchmark |
| `FIRE/ModelInference` | Extraction (`ee.py`, `rae.py`) on FIRE |
| `FIRE/PerformanceAnalysis` | Evaluation on FIRE |
| `PaperAnalysis` | Tables and figures of the paper |

## Setup

Python 3.12 (tested with 3.12.13). In each module:

```bash
uv venv --python 3.12 --seed .venv
. .venv/bin/activate
pip install -r requirements.txt
```

To run the language models on the GPU, install `llama-cpp-python` with CUDA support: `CMAKE_ARGS="-DGGML_CUDA=on" pip install -r requirements.txt`.

## Configuration

Each script is configured through the global variables at its top: input and output paths, model names and run settings. Set them before running a script; empty paths (`""`) must be filled in.

## Data

The data, model outputs and evaluation results are archived on Zenodo: https://doi.org/10.5281/zenodo.24369384

## Citation

If you use this code or the data, please cite the data archive:

```
İmal, B., İnan, E., & Öztürk, C. (2026). Data for: Mapping supplier and customer networks from SEC filings with a small open language model (Version 1.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24369384
```

The citation of the paper will be added once it is published.

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The data archived on Zenodo are released under CC BY 4.0.
