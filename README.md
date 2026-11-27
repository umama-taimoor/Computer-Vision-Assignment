<img width="1106" height="229" alt="image" src="https://github.com/user-attachments/assets/b4824efe-fcb9-4a00-b73a-0cf969e713d6" /># Computer-Vision-Assignment
Computer Vision image classification comparing Dense RootSIFT Bag of Visual Words (BoVW) against 5 pre-trained ImageNet-1K/22K vision models using Linear SVMs and 5×5 Repeated Stratified Cross-Validation on the Pizza, Steak, Sushi dataset.

## METHODOLOGY
1. Dataset Consolidation: The provided train/ (225 images) and test/ (75 images) splits are merged into a single unified dataset of 300 images.
2. Leakage-Free Cross-Validation: Both pipelines are evaluated using RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42) (25 total runs). All data-dependent transformations (K-Means codebook clustering and TF-IDF fitting) are fit strictly on the training fold before transforming the validation/test fold.
3. Classifier & Confidence Scoring: A One-vs-Rest Linear SVM (SVC(kernel='linear', C=1.0)) is trained per fold. Out-of-fold signed decision function distances are averaged across repeats to rank the Top-10 Positives (highest-confidence true class samples) and Top-10 Hard Negatives (highest-scoring non-class samples).

# Assignment 1: Dense SIFT + Bag of Visual Words (BoVW) + Linear SVM
1. Preprocessing: Images are converted to single-channel grayscale and resized to 256 × 256 pixels.
2. Dense Grid Sampling: A uniform 2D keypoint lattice (stride = 8 px, patch diameter = 16 px) extracts 32 × 32 = 1,024 keypoints per image.
3. RootSIFT Extraction: 128-D SIFT descriptors are L1-normalized followed by an element-wise square root (RootSIFT) to improve Euclidean distance clustering.
4. Codebook Construction: Inside each CV fold, MiniBatchKMeans clusters training descriptors into K in {10, 50, 100, 200, 400} visual words.
5. Quantization & Normalization: Descriptors are quantized into $K$-bin frequency histograms, re-weighted with TF-IDF, and L2-normalized prior to Linear SVM classification.

# Assignment 2: Pre-trained CNN/ConvNet Encodings + Linear SVM
1. Preprocessing: Images are converted to 3-channel RGB and transformed using each backbone's exact ImageNet normalization and spatial resolution (timm.data.create_transform).
2. Feature Extraction: Five public ImageNet-1K/22K models from Hugging Face (timm) are loaded with their classification heads removed (num_classes=0) in evaluation mode (torch.no_grad()):
          timm/densenet121.ra_in1k (1024-D)
          timm/convnext_small.fb_in22k_ft_in1k (768-D)
          timm/efficientnet_b0.ra_in1k (1280-D)
          timm/mobilenetv3_large_100.ra_in1k (1280-D)
          timm/resnet101.a1h_in1k (2048-D)
3. Embedding Normalization: Extracted pooled feature vectors are L2-normalized (norm='l2') before Linear SVM training.

## RESULTS
# Assignment 1:
Visual Words (K)      Accuracy                Precision               Recall               F1-Score 
10                  0.3793 ± 0.0672         0.3608 ± 0.0854        0.3734 ± 0.0666      0.3413 ± 0.0763
50                  0.5440 ± 0.0567         0.5480 ± 0.0577        0.5437 ± 0.0560      0.5410 ± 0.0568
100                 0.5767 ± 0.0514         0.5825 ± 0.0574        0.5755 ± 0.0508      0.5730 ± 0.0526
200                 0.6040 ± 0.0665         0.6132 ± 0.0678        0.6041 ± 0.0665      0.6020 ± 0.0669
400                 0.6067 ± 0.0663         0.6118 ± 0.0687        0.6070 ± 0.0655      0.6046 ± 0.0675

The greatest accuracy was achieved with 400 words.

# Assignment 2
Model ID (1K / 22K)                Emb. Dim        Accuracy                Precision            Recall             F1-Score 
densenet121.ra_in1k                 1024        0.9427 ± 0.0177        0.9470 ± 0.0158      0.9428 ± 0.0175    0.9429 ± 0.0174
convnext_small.fb_in22k_ft_in1k     768         0.9780 ± 0.0154        0.9794 ± 0.0145      0.9779 ± 0.0152    0.9780 ± 0.0154
efficientnet_b0.ra_in1k             1280        0.9527 ± 0.0209        0.9568 ± 0.0190      0.9530 ± 0.0205    0.9530 ± 0.0208
mobilenetv3_large_100.ra_in1k       1280        0.9627 ± 0.0202        0.9652 ± 0.0189      0.9629 ± 0.0197    0.9628 ± 0.0200
resnet101.a1h_in1k                  2048        0.9387 ± 0.0339        0.9475 ± 0.0274      0.9387 ± 0.0339    0.9393 ± 0.0336

convnext_small.fb_in22k_ft_in1k achieved the greatest accuracy i.e. 97.8%

# Usage Instructions
1. Install dependencies
   pip install -r requirements.txt
2. Configure Dataset Paths:
Update TRAIN_DIR, TEST_DIR, and OUTPUT_DIR at the top of assignment1_bovw.py and assignment2_pretrained_encodings.py to point to your local or Google Drive train/ and test/ folders.
3. Run Assignment 1 (Dense SIFT BoVW):
   python 23P0010_Assignment1_CV.py
4. Run Assignment 2 (Pre-trained CNN Encodings):
   python 23P0010_Assignment2_CV.py










