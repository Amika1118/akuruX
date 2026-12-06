# Sinhala image-to-Excel (personal Colab project)

Implementation lives in `.py` modules. `AkuruX.ipynb` is only the Colab
orchestrator: it installs packages, imports modules, uploads files, runs training,
runs inference, displays a review table, and exports the workbook.

Dataset ZIP:
```
dataset.zip
  annotations.csv
  images/
    sheet01_crop01.jpg
    sheet02_crop01.jpg
```
CSV columns: `image_path`, `target_json`, and `group_id` (required).
Use exact Sinhala Excel headings in JSON. `group_id` must identify the original
monthly sheet so all its crops remain in one split. Each image path is relative
to `annotations.csv` unless absolute. Labels must be manually verified.

In Colab, store the ZIP at `MyDrive/AkuruX/dataset.zip`. Training checkpoints and
the final adapter are saved under `MyDrive/AkuruX/training_run` so they persist
after the runtime ends; a later run resumes from the latest checkpoint. Remove
the `outputs/checkpoints` folder in Drive if you intentionally want to start fresh.
Set `AKURUX_ROOT` before training to change this location.
The notebook uses one bounded dependency list from `requirements.txt`; because
GPU/package compatibility depends on the Colab runtime, rerun the GPU training
smoke test after changing dependency versions.

This is an experimental starter. Colab Free GPU availability is variable.
The model's generated confidence is not calibrated; all predictions default to
REVIEW and are not written until explicitly approved.

Excel mapping is configured for the supplied workbook's sheet
`මාසික අමු ආහාර ලැබිම්`, headings row 5, days column A, daily rows 6–36.
Check these coordinates again if the workbook template changes.
