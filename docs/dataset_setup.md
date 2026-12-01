# Dataset Setup for Kaggle

## Recommended starting dataset: NIH ChestX-ray14

Use the NIH Clinical Center's ChestX-ray14 dataset, adding it to Kaggle as the `nih-chest-xrays/data` dataset. The collection contains 112,120 images from 30,805 patients and provides 14 report-mined findings, including all five targets used here. The NIH dataset metadata includes a patient identifier; the training code assigns patients, not individual images, to partitions. Consult the [NIH source page](https://nihcc.app.box.com/v/ChestXray-NIHCC) and its attribution/use terms before using the Kaggle mirror. A Kaggle mirror is listed [here](https://www.kaggle.com/datasets/nih-chest-xrays/data).

This is a practical baseline, not a perfect reference standard. Labels were extracted from radiology reports using NLP; the model is trained to reproduce those labels. Treat missing-from-report labels as dataset negatives only, not confirmed clinical negatives. Results from this dataset alone do not establish performance at another hospital.

## Kaggle notebook steps

1. Review and accept the dataset's source terms before adding it to a notebook.
2. Add the NIH Chest X-rays dataset to the notebook inputs.
3. Add `pulmoai_research_bundle.zip` as a second input dataset.
4. Select a GPU accelerator. Turn on notebook internet if using pretrained torchvision weights.
5. Open `research/kaggle/pulmoai_nih_multilabel.ipynb` and run cells in order.
6. Download `/kaggle/working/pulmoai/` artifacts from the notebook output after the run.

The notebook discovers `Data_Entry_2017.csv` and the image folders under `/kaggle/input`. No dataset is downloaded by this project. Never upload patient images or restricted data to public Kaggle datasets.

## Expected metadata

The loader expects NIH's `Data_Entry_2017.csv` with columns `Image Index`, `Finding Labels`, and `Patient ID`. It resolves each image filename by scanning the attached input tree. It rejects duplicate filenames, duplicate metadata image IDs, missing patient IDs, missing image files, and malformed required columns.

Target mapping:

| Model output | NIH label |
| --- | --- |
| Pneumothorax | Pneumothorax |
| Pleural Effusion | Effusion |
| Cardiomegaly | Cardiomegaly |
| Atelectasis | Atelectasis |
| Pulmonary Edema | Edema |

Only these targets are learned; other NIH labels are counted in the metadata audit but omitted from the output head. The actual image/patient and class counts are generated from the attached dataset at runtime, never hard-coded.
