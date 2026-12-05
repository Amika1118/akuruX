# Sinhala image-to-Excel (personal Colab project)

Implementation lives in `.py` modules. `colab_runner.ipynb` is only the Colab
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
CSV columns: `image_path`, `target_json`, `group_id`.
Use exact Sinhala Excel headings in JSON. `group_id` must identify the original
monthly sheet so all its crops remain in one split. Labels must be manually verified.

This is an experimental starter. Colab Free GPU availability is variable.
The model's generated confidence is not calibrated; all predictions default to
REVIEW and are not written until explicitly approved.

Excel mapping is configured for the supplied workbook's sheet
`මාසික අමු ආහාර ලැබිම්`, headings row 5, days column A, daily rows 6–36.
Check these coordinates again if the workbook template changes.
