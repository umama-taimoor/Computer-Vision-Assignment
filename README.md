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
<img width="1125" height="228" alt="image" src="https://github.com/user-attachments/assets/6c4c33b6-c786-4e4d-983b-aeefbee29bc7" />

# Assignment 2
<img width="1684" height="232" alt="image" src="https://github.com/user-attachments/assets/31cfd7fb-4f75-432e-9d90-bc3cbaaf0c7a" />

# Usage Instructions
(the code was run on google colab)
1. Install dependencies
   pip install -r requirements.txt
2. Configure Dataset Paths:
Update TRAIN_DIR, TEST_DIR, and OUTPUT_DIR at the top of 23P0010_Assignment1_CV.py and 23P0010_Assignment2_CV.py to point to your local or Google Drive train/ and test/ folders.
3. Run Assignment 1 (Dense SIFT BoVW):
   python 23P0010_Assignment1_CV.py
4. Run Assignment 2 (Pre-trained CNN Encodings):
   python 23P0010_Assignment2_CV.py










