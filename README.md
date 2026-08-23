# Brain Tumor MRI Classification

## Summary

This research uses EfficientNetB0 with transfer learning to classify brain images into four categories: glioma, meningioma, pituitary tumor and no tumor. Building on previous work involving CNN-based medical image classification, the project explores a newer architecture and a different medical imaging task.

There are two stages of training. First, the pretrained EfficientNetB0 backbone is frozen while a new classification head is trained. In the second stage, selected upper layers of EfficientNetB0 are unfrozen and fine-tuned using a lower learning rate.

## 1. Motivation

This project examines a commonly used two-stage transfer learning approach for brain tumor classification. Instead of focusing only on overall accuracy, the analysis also considers how fine-tuning affects the model's predictions on individual classes.

## 2. Dataset

Brain Tumor MRI Dataset from Kaggle, containing a clean and combined collection of brain images [3].

**Classes:**
- Glioma
- Meningioma
- Pituitary tumor
- No tumor

The original training folder was divided into training and validation sets using an 85/15 split with a fixed seed to maintain reproducibility. The dataset's testing folder was kept completely separate and was used only for the final evaluation.

## 3. Methodology

### 3.1 Model Architecture

The model uses EfficientNetB0 [4], pretrained on ImageNet, as its feature extraction backbone. The original ImageNet classification layer was removed by setting `include_top=False`.

A new classification head was added on top:
- GlobalAveragePooling2D
- Dropout
- Dense
- Dropout
- Dense

The final softmax layer produces probabilities for the four classes.

### 3.2 Preprocessing and Augmentation

All MRI images were resized to 224×224 pixels and processed using the preprocessing function expected by EfficientNet.

To improve generalization:
- Rotation of up to ±30°
- Width shift of up to ±20%
- Height shift of up to ±20%
- Zoom variations of up to ±20%

Horizontal flip was intentionally excluded because mirroring an MRI image can change anatomical orientation and may alter clinically meaningful spatial information.

### 3.3 Two-Stage Training Strategy

The model was trained in two separate phases.

**Phase 1: Frozen base feature extraction**

The training used:
- Adam optimizer
- Initial learning rate: 1e-3
- Categorical cross-entropy loss
- Early stopping
- Learning rate reduction when validation loss stopped improving

**Phase 2: Partial fine-tuning**

In this phase, the top 20 layers of EfficientNetB0 were unfrozen. This increased the total number of trainable parameters to approximately 2.67 million. The model was trained for another 10 epochs using a much smaller learning rate of 1e-5.

The purpose of this stage was to allow higher-level pretrained features to gradually adapt to MRI-specific visual patterns while minimizing the risk of damaging useful features learned from ImageNet.

This staged approach is supported by prior work on transfer learning. Yosinski et al. [1] demonstrated that lower layers of pretrained neural networks tend to learn general visual features that transfer well across tasks, while higher layers become increasingly task-specific. Dobrzycki et al. [2] showed that selective freezing and fine-tuning can provide an effective and computationally efficient alternative to either freezing the entire model or retraining all layers.

This approach is also consistent with guidance from a systematic literature review of 121 medical imaging transfer learning studies, which recommends first training only the final classification layers with the pretrained backbone frozen, then, if performance needs refinement, incrementally unfreezing convolutional layers from top to bottom using a low learning rate [8]. A separate empirical comparison of eight fine-tuning strategies across medical imaging domains (including MRI) found that combining an initial frozen-backbone training stage with subsequent fine-tuning produced meaningful improvements in the majority of tested cases [9].

## 4. Results

### 4.1 Overall Performance

| Metric | Phase 1 (frozen base) | Phase 2 (fine-tuned) |
|---|---|---|
| Test accuracy | 87.3% | 85.0% |
| Test loss | 0.4091 | — |

Overall accuracy changed only slightly after fine-tuning. The frozen model achieved 87.3%, while the partially fine-tuned model achieved 85.0%. However, examining class-level performance reveals a more interesting change in model behavior.

### 4.2 Per-Class Recall

| Class | Phase 1 Recall | Phase 2 Recall |
|---|---|---|
| Glioma | 68.5% (274/400) | 70.0% (280/400) |
| Meningioma | 82.5% (330/400) | 74.0% (297/400) |
| No tumor | 99.75% (399/400) | 99.0% (398/400) |
| Pituitary | 98.5% (394/400) | 98.0% (392/400) |

### 4.3 Confusion Matrices

**Phase 1 — Frozen Base**
![Phase 1 Confusion Matrix](images/confusion_matrix.png)

**Phase 2 — Fine-tuned**
![Phase 2 Confusion Matrix](images/confusion_matrix_v2.png)

## 5. Findings

The main finding from this experiment was that fine-tuning did not improve every class equally. It altered the distribution of classification errors rather than reducing them uniformly.

The most notable improvement occurred for glioma, with recall increasing from 68.5% to 70.0%. At the same time, meningioma recall decreased considerably, from 82.5% to 74.0%. As a result, the overall test accuracy declined slightly, from 87.3% to 85.0%.

The no-tumor and pituitary tumor classes remained highly stable, with recall at or above approximately 98% in both training phases. This suggests that these two categories contain sufficiently distinct visual characteristics for EfficientNetB0's pretrained features to separate them effectively, even without extensive fine-tuning.

Most of the model's difficulty was concentrated in distinguishing glioma from meningioma. These tumor types can share similar appearances in certain images and viewing orientations, making their separation more challenging than distinguishing tumor from healthy scans or from pituitary tumors.

One possible explanation for the observed trade-off is that the small fine-tuning learning rate allowed the upper EfficientNet layers to adjust the decision boundary between glioma and meningioma. However, the limited amount of fine-tuning may not have been sufficient to optimize this boundary equally for both classes. Consequently, the model became more sensitive to glioma features while losing some of its previous ability to identify meningioma correctly.

The glioma-meningioma confusion is also reported in the medical imaging literature [6]. Gliomas may occasionally display imaging characteristics commonly associated with meningiomas, including features such as the dural tail sign, CSF cleft sign, or broad dural contact [6]. These similarities can create ambiguity even during expert radiological interpretation.

Several published deep learning studies using the same four-class classification setting have reported similar difficulties with meningioma classification [5, 6]. Comparative studies have also found EfficientNetB0 to perform competitively in handling this confusion compared with architectures such as VGG16, VGG19, DenseNet121, and conventional CNN models [5, 6].

From a practical medical perspective, the change in error distribution may matter more than the small change in overall accuracy. Missing a glioma entirely may have different consequences than confusing glioma with another tumor type, when both predictions still indicate that a tumor is present.

Under this interpretation, the improved glioma sensitivity in Phase 2 could potentially be useful even though the model's total accuracy decreased slightly. This highlights why accuracy alone may not fully describe the practical behavior of a medical image classifier.

## 6. Limitations

Several limitations remain in the current experiment.

- Only one training and validation split was used. K-fold cross-validation would provide stronger evidence that the observed glioma-meningioma trade-off is consistent rather than dependent on one particular split.
- Fine-tuning was limited to the upper 20 layers of EfficientNetB0 and used a conservative learning rate. Different fine-tuning depths or learning rate schedules may produce different results.
- The model was evaluated only on the held-out test portion of the same dataset. No independent external dataset from another hospital, scanner, or imaging protocol was used.
- Misclassified images were not systematically inspected. Visual analysis or interpretability methods could help determine whether the model's mistakes occur on genuinely ambiguous scans or result from irrelevant visual cues.
- Phase 1's per-class recall figures were derived from the confusion matrix rather than a printed classification report; a report was generated directly for Phase 2 only.

## 7. Future Work

Future extensions of this project could include:

- Applying Grad-CAM or another interpretability method to visualize which regions influence glioma and meningioma predictions, particularly for incorrectly classified images.
- Testing class-weighted loss or focal loss to improve performance on the more difficult tumor categories.
- Comparing EfficientNetB0 with a modern architecture such as ConvNeXt to determine whether the same class-specific trade-off appears with a different backbone.
- Exploring an ensemble combining the Phase 1 and Phase 2 models, given that they demonstrate different strengths across the glioma and meningioma classes.

## 8. Related Work

This project continues earlier research involving transfer learning for Alzheimer's disease classification using MRI scans from the ADNI dataset. That work, comparing VGG19, InceptionV3, and ResNet50, was published in the IEEE ICIEV/icIVPR 2020 conference proceedings [7].

The current project follows a similar transfer-learning framework while shifting to a newer neural network architecture and a different clinical imaging task.

## References

1. Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *Advances in Neural Information Processing Systems*, 27. arXiv:1411.1792.
2. Dobrzycki, A. D., Bernardos, A. M., & Casar, J. R. (2025). An Analysis of Layer-Freezing Strategies for Enhanced Transfer Learning in YOLO Architectures. arXiv:2509.05490.
3. Brain Tumor MRI Dataset. Kaggle. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
4. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML*.
5. Multi-Class Brain Tumor Classification Using Advanced Deep Learning Models: A Comparative Study. arXiv:2606.18682.
6. Lightweight Transfer Learning Models for Multi-Class Brain Tumor Classification: Glioma, Meningioma, Pituitary Tumors, and No Tumor MRI Screening. *Journal of Imaging Informatics in Medicine* (2025).
7. Abed, M. T., Fatema, U., Nabil, S. A., Alam, M. A., & Reza, M. T. (2020). Alzheimer's Disease Prediction Using Convolutional Neural Network Models Leveraging Pre-existing Architecture and Transfer Learning. *2020 Joint 9th International Conference on Informatics, Electronics & Vision (ICIEV) and 2020 4th International Conference on Imaging, Vision & Pattern Recognition (icIVPR)*. IEEE.
8. Transfer learning for medical image classification: a literature review. *BMC Medical Imaging*, 22 (2022).
9. Comparison of fine-tuning strategies for transfer learning in medical image classification. arXiv:2406.10050 (2024).

https://arxiv.org/pdf/1411.1792
https://arxiv.org/pdf/2509.05490
