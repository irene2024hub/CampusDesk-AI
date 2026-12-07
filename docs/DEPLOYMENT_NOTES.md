# Deployment notes

## Deployment entry point

`app.py` in this package is the Hugging Face Space-ready application. It uses the saved passage index and fitted baseline classifier packaged under `artifacts/`. It is deliberately paired with the files in this folder. Do not replace it with a different notebook-generated `app.py` unless its artefact paths and interfaces are checked together.

## Required runtime assets

The application expects:

- `data/source_manifest.csv`
- `data/amendment_register.csv`
- all files named by the source manifest under `data/notices/`
- `artifacts/checkpoints/baseline.joblib`
- `artifacts/index/passages.json`
- `artifacts/index/passage_embeddings.npy`
- `artifacts/run_metadata.json`

`passages.json` and `passage_embeddings.npy` must remain paired and in the same order. Do not regenerate or reorder one without regenerating the other with the same embedding model.

## Dependency compatibility

The package pins Gradio to `6.32.0`, matching the Space README metadata, and scikit-learn to `1.6.1` for the serialized classifier artefact. Keep these versions aligned unless the classifier is retrained and the application is re-tested.

## Smoke test

From the repository root:

```bash
python -m py_compile app.py
python -m unittest discover -s tests -v
```

These checks validate Python syntax and packaged data/artefact consistency. They do not download the language models or prove that a full model inference succeeds on the target hardware.
