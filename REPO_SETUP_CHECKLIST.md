# Repository Publication Checklist

1. Create a public repository named `vindr-mammo-lesion-detection`.
2. Replace `<github-username>` in `README.md` after the GitHub repository is created.
3. Review the MIT license choice and author name.
4. Upload this folder without any dataset, labels, weights, or patient-level predictions.
5. Add a short repository description:
   `YOLOv8s and Faster R-CNN comparison for Mass and Suspicious Calcification detection on a study-level VinDr-Mammo subset.`
6. Suggested topics:
   `mammography`, `medical-imaging`, `object-detection`, `vindr-mammo`, `yolov8`, `faster-rcnn`, `pytorch`.
7. Check that README images render correctly.
8. Run the syntax check below:

```bash
python -m py_compile scripts/*.py
```

9. Verify that the notebook has no saved cell outputs before upload.
10. Optionally create a GitHub Release for aggregate results or permitted trained weights.
11. Add the final GitHub URL to the interview slide deck.
