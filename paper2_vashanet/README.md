# Paper 2: VashaNet

M. Raquib, M. A. Hossain, M. K. Islam, M. S. Miah, "VashaNet: An automated system for recognizing handwritten Bangla basic characters using deep convolutional neural network", *Machine Learning with Applications* 17 (2024) 100568. https://doi.org/10.1016/j.mlwa.2024.100568

No public code, so this is our own implementation of the paper's Table 3.

## How the method works
A plain CNN reads a 224x224 image of one character. Nine convolution layers find strokes, then shapes; pooling shrinks the image; two dense layers and a softmax choose one of 50 characters. Batch normalisation and dropout (0.3) limit overfitting.

**Check of the rebuilt network:** the layers in Table 3 add up to 1,035,794 parameters, and ours has exactly 1,035,794. The paper's text says the second and third convolutions are 3x3, but their parameter counts in the table (12,832 and 51,264) are only possible with 5x5, so we use 5x5.

## What we had to change or choose
| Topic | Paper | Ours | Why |
|---|---|---|---|
| Data | Own dataset (on request) and 5,750 images of CMATERdb 3.1.2 | BanglaLekha-Isolated, same 50 characters | The first is not public, and we did not find 3.1.2 among the downloads in the official CMATERdb archive |
| Amount | 115 images per class, split 80/10/10 | Same | |
| Skew correction, grid removal | Yes | No | Our images are already single cropped characters |
| Learning rate | 0.008 in one place, 0.0008 in others | 0.0008 | The paper reports 0.0008 as best |
| Batch size, epochs, optimizer | 24, 50, Adam | Same | |
| Loss, blur size, dilation size | Not stated | Cross-entropy, 3x3, 3x3 | Usual choices |

Because the data differs, an exact match with the paper is not expected.

## Results
Not run yet. To be filled from the notebook's logs.

| Run | Test accuracy | F1 |
|---|---|---|
| Paper, own data | 94.60% | 94.62% |
| Paper, CMATERdb 3.1.2 | 94.43% | 93.74% |
| Ours, 115 per class, mean of 3 seeds | | |
| Ours, 1,000 per class, 15 epochs | | |

So far the code has only been tested on a CPU, with compound characters from CMATERdb 3.1.3.1 as a stand-in. That test shows that the code runs and the network learns. It is not a result.

## Run it
Upload `vashanet_colab.ipynb` to Google Colab, choose a T4 GPU and follow its first cell. Or locally:

    python vashanet.py --data PATH --seed 1
