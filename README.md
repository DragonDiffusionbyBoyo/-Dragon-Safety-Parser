# Dragon-Safety-Parser

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/E1E01W3X6E)

Point it at folders of models. It reads their structure **without loading them**,
shows progress and a summary, and can quarantine anything nasty.

## Run it

    python -m venv .venv
    .venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
    pip install -r requirements.txt
    python app.py

It opens in your browser on your own machine only (127.0.0.1). Use its own venv,
not your ComfyUI one. It does not need torch.

## What the colours mean

| Status | Meaning |
|---|---|
| DANGER | Would import something a model has no business using, or is a pickle dressed as safetensors |
| REVIEW | Unusual, damaged or whole-model pickle (e.g. YOLO). Often innocent; look before using |
| UNCHECKED | A format it cannot vouch for (GGUF is signature only; H5, NPY etc. not checked) |
| OK | Nothing found by these checks |

## What it checks

- **safetensors / sft:** header, data types, shapes and offsets; hidden gaps, extra or missing data.
  Tensor data is not read, so it is quick even on very large files.
- **ckpt / pt / pth / bin / pkl:** lists what the pickle would import, against a short allow-list.
  Nothing is unpickled.

- **gguf:** metadata and tensor layout, chat templates and system prompts searched for template
  escapes, download/run commands, web addresses and steering wording, and programs stuck on the
  end of the file. It is pattern matching, so cleverly worded instructions can get past it, and
  Modelfiles, tokenizer configs and scripts beside the model are not read.
- **onnx:** external data paths that leave the model's folder, missing data files, custom
  operators, and pickle or zip files in disguise. No extra packages needed.

## Quarantine

Off until you tick the box and press the button. Files are **moved and renamed**
(`.quarantined`), never deleted, and logged with a SHA-256 in `manifest.jsonl`.
"Restore everything" puts them back. Another drive works but copies the whole file.

## What it is not

Not a virus scanner, and OK is not a guarantee. It does not catch bad weights
(a model trained to misbehave), unknown bugs in the libraries that read files, or
anything in custom node code. Folder links and junctions are not followed, so
add those targets as folders of their own.

## Test

    python test_scanner.py
