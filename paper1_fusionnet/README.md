# Paper 1: FusionNet

A. Hossen, M. A. Ullah, "FusionNet: A KNN-MLP Hybrid Model for Bengali Handwritten Digit Recognition using HOG and LBP Features", *Informatica* 49 (2025) 787-800. https://doi.org/10.31449/inf.v49i4.9117

Authors' code: https://github.com/A-H-Sumon/FusionNet. Dataset: NumtaDB, https://www.kaggle.com/datasets/BengaliAI/numta (72,045 labelled digits).

## How the method works
1. Turn each image into black and white and shrink it to 28x28.
2. Turn the image into a list of numbers (features).
3. KNN looks at the 11 most similar training images and guesses the digit.
4. That guess is added to the features, and an MLP with layers of 448, 192 and 96 units decides.

## What the released code does differently from the paper
Read `NumtaDbFusionNet.ipynb` in the authors' repository to see both points.

1. **Features.** The paper describes HOG + LBP. The NumtaDB notebook computes them but then trains the classifier on 128 features from a small CNN.
2. **Label leakage in training.** The extra column is the KNN guess for test images, but for training images it is the *true label* (`np.hstack((X_train_features, y_train.reshape(-1, 1)))`). The MLP can read the answer from that column. The cross-validation folds are cut from the same table, so their validation rows contain the answer too.

The test images do not contain their labels, so the test accuracy of 96.27% is not leaked. The cross-validation score of 99.87% is.

We run the released version, the same setup with the HOG + LBP features the paper describes, and a corrected version in which training rows get a KNN guess from a model that never saw them (`--knn-column oof`).

## A limit of the paper's test
NumtaDB's makers split the data so that no writer appears in both training and testing. The paper (and so we) use only the `training-*` folders and split them at random, so the same writer can be in both parts. This can make 96.27% look better than it would be on new writers.

## Results on NumtaDB
Not run yet. To be filled from the notebook's logs.

| Run | Features | Training column | CV accuracy | Test accuracy |
|---|---|---|---|---|
| Paper | HOG + LBP (text) | | 99.87% | 96.27% |
| Ours, as released | CNN | true label | | |
| Ours, paper's features | HOG + LBP | true label | | |
| Ours, corrected | HOG + LBP | KNN guess | | |
| Ours, corrected | CNN | KNN guess | | |
| Ours, no KNN step | HOG + LBP | none | | |

## Results on a small extra dataset: CMATERdb 3.1.1
6,000 digits (4,800 train, 1,200 test), run on 28 December 2026 on a 4-core CPU. **The paper does not use this dataset, so these numbers cannot be compared with its 96.27%.** They test the code and the leakage point.

| Features | Training column | CV accuracy | Test accuracy | KNN alone, test | Final answer = KNN guess |
|---|---|---|---|---|---|
| CNN | true label | 99.60% | 97.25% | 97.33% | 99.6% |
| CNN | KNN guess | 98.56% | 97.42% | 97.33% | 98.9% |
| HOG + LBP | true label | 98.06% | 95.67% | 93.33% | 95.3% |
| HOG + LBP | KNN guess | 96.29% | 96.67% | 93.33% | 93.5% |
| HOG + LBP | none | 96.23% | 96.42% | 93.33% | 93.5% |

What this shows:
- With true labels in the column, cross-validation is 2.4 points above test for both feature types. With HOG + LBP the gap disappears once the column is corrected.
- With CNN features some gap remains (98.56% against 97.42%), probably because the CNN was trained on the labels of all training rows, including each validation fold.
- In the released setup the final answer equals the KNN guess for 99.6% of test images, so the MLP adds almost nothing.
- Test accuracies differ by about 1 point between versions. With 1,200 test images and one seed, that is too small to rank them.

## Run it
Upload `fusionnet_colab.ipynb` to Google Colab and follow its first cell. No Kaggle account is needed. Or locally:

    python fusionnet.py --numtadb PATH --features cnn --knn-column label

Settings not taken from the notebook: seeds (the authors set none for the networks) and no Optuna search (we use the best values they report). The notebook's image augmentation is not reproduced because its result is never used for training.
