# Research Limitations

- The NIH ChestX-ray14 labels are extracted from radiology reports and contain label noise. The model learns those labels rather than confirmed disease states.
- An unlisted target label is mapped to 0 for compatibility with NIH's multi-hot annotation convention; this is not a guarantee that the finding was absent.
- Images come from one institutional source and do not establish performance at another site, scanner, population, or workflow.
- Patient-level random splitting prevents patient overlap but does not guarantee demographic, temporal, or institution-level independence.
- The current baseline has no external validation and is not validated for clinical use.
- Sigmoid outputs are scores. They must not be described as calibrated clinical confidence without calibration evaluation.
- Grad-CAM is an interpretability aid and can be misleading; a heatmap does not prove the model used the indicated anatomy.
- This project is an academic research prototype only, not for diagnosis, triage, treatment, or other medical decision-making.
