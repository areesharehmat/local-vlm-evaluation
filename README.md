# Local VLM Evaluation

A small CPU benchmark of [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), built with PyTorch and Hugging Face Transformers. It generates nine labelled images locally and asks one color, shape and count question per image.

## Results

The recorded Windows CPU run used four threads, a single image view and greedy generation of up to four new tokens. The model revision was `d039ab0d4b9311b617e8ffec1d06c8464aeb3`.

| Task | Correct | Accuracy |
| --- | ---: | ---: |
| Color | 9/9 | 100% |
| Shape | 5/9 | 55.6% |
| Count | 9/9 | 100% |
| Overall | 23/27 | 85.2% |

The model took 151.6 seconds across 27 questions, or 5.62 seconds per question on average. Model loading took 2.92 seconds with the weights already cached. Timing includes input preparation and generation and excludes image creation and model loading.

The scoring script matches the first recognised answer token to the expected label. Shape answers such as “rectangle” for a square and “sphere” for a circle do not match the labels. Inspect `predictions.json` for the raw outputs.

## Time estimate

At an assumed 30 seconds per image to answer all three questions manually, nine images would take 270 seconds. The recorded inference took 151.6 seconds, a hypothetical saving of 118.4 seconds (43.8%) before review and setup. No human baseline was measured. The estimate does not account for correcting errors or model download time.

## Run locally

Use Python 3.12 in a virtual environment.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py --output results --threads 4
```

The first run downloads model weights from Hugging Face. Once cached, use `python evaluate.py --output results --threads 4 --offline`. The model files are not included in this repository. Review the model card for its license and usage terms.

## Scope and limitations

The dataset contains only nine synthetic images with simple geometric shapes. The result is a smoke test of the evaluation pipeline and does not measure performance on real photographs, documents or general VLM tasks. Image splitting is disabled to reduce CPU cost. Results may vary with hardware and library versions.

The script saves images, per-question predictions and a JSON summary. The included results are from the recorded run. Generated files can be written to a separate folder with `--output`.

The repository includes the recorded `summary.json` and `predictions.json` at the root. Running the script regenerates the images under the output folder.
