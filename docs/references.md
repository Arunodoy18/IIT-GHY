# The paper's 32 references, sorted by what they mean for this project

**Priority:** ★★★ needed to build or check our implementation · ★★ needed for baselines/comparison · ★ background only

**Access:** *Open* = freely available (arXiv / open proceedings / GitHub) · *Paywall* = needs a library login
(IEEE Xplore, Elsevier, ACM, Springer, which IIT Guwahati's library usually provides) · *?* = not checked yet

## A. Building blocks we implement (★★★)

| # | Reference | Why it matters | Access |
|---|-----------|----------------|--------|
| 17 | Hochreiter & Schmidhuber, *Long short-term memory*, Neural Comput. 1997 | The LSTM inside sLSTM | Open (author copies) |
| 20 | Tan & Le, *MixConv: mixed depthwise convolutional kernels*, BMVC 2019 | The MixConv branch | Open (arXiv 1907.09595) |
| 21 | Liu, Ting & Zhou, *Isolation forest*, ICDM 2008 | The per-user authenticator | Open (author copies) |
| 18 | Chollet, *Xception: depthwise separable convolutions*, CVPR 2017 | Depthwise convolution used by MixConv | Open (CVF open access) |
| 19 | Tan & Le, *Rethinking model scaling for CNNs* (EfficientNet), ICML 2019 | Why kernel size matters | Open (arXiv 1905.11946) |
| 26 | Cho et al., *RNN encoder–decoder* (GRU), EMNLP 2014 | The paper contrasts its switch gate with GRU gates | Open (arXiv 1406.1078) |
| 27 | Srivastava, Greff & Schmidhuber, *Training very deep networks* (Highway), NeurIPS 2015 | Closest existing idea to the switch gate | Open (arXiv 1507.06228) |

## B. Datasets (★★★)

| # | Reference | Why it matters | Access |
|---|-----------|----------------|--------|
| 12 | Fülöp et al., *Balabit mouse dynamics challenge data set* | Main dataset | Open: github.com/balabit/Mouse-Dynamics-Challenge |
| 28 | Antal, Fejér & Buza, *SapiMouse*, SACI 2021 | Second dataset + FCN baseline | ? (paper Paywall, dataset public) |
| 14 | Antal & Dénes-Fazakas, *User verification based on mouse dynamics: a comparison of public data sets*, SACI 2019 | How others split Balabit/DFL | ? |

## C. Baselines in Table 3 / Fig. 6 (★★)

| # | Reference | Baseline | Access |
|---|-----------|----------|--------|
| 29 | Tan et al., *Adversarial attacks on remote user authentication using behavioural mouse dynamics*, IJCNN 2019 | 2D-CNN | ? |
| 30 | Khan et al., *Mouse dynamics behavioral biometrics: a survey*, ACM CSUR 2024 | GBM / RF handcrafted-feature setting | Paywall (ACM) |
| 28 | (above) SapiMouse | FCN | ? |
| 15 | Tao et al., *Insider user authentication based on improved TCN*, High-Confid. Comput. 2023 | ECA-TCN (same group) | ? (journal is open access) |
| 31 | Y. Yu, master's thesis, GUET 2024 (in Chinese) | AcLSTM-CNN, the strongest baseline | Hard to get |

## D. Related work, mouse dynamics (★)

| # | Reference | Approach |
|---|-----------|----------|
| 2 | Traore et al., Digital Home 2012 | Bayesian net, mouse + keystroke, EER 8.21% |
| 3 | Bours & Fullu, IIH-MSP 2009 | Login via mouse, distance metrics |
| 4 | Siddiqui, Dave & Seliya, ICECET 2021 | Random Forest, Minecraft data, 92% acc |
| 5 | Gao et al., IWCMC 2020 | GA + SVM + k-NN fusion |
| 6 | Almalki, Chatterjee & Roy, SpaCCS 2019 | Three ML classifiers on clickstreams |
| 7 | Abin, Hosseini & Raj, 2023 | One-class SVM + PSO |
| 8 | Zhang & Bai, Digit. Signal Process. 2024 | Butterworth filter + PCA |
| 9 | Hu et al., Secur. Commun. Netw. 2019 | CNN on trajectory images |
| 10 | Chong, Elovici & Binder, IEEE TIFS 2019 | CNN/RNN/hybrid comparison |
| 11 | Antal & Fejér, Acta Univ. Sapientiae 2020 | 1D-CNN on Balabit |
| 13 | Mazumdar & Sundaram, IEEE TIFS 2025 | Recurrence plots + vision transformer |
| 16 | László et al., SALE 2024 | Recurrent mesh model |

## E. Background (★)

| # | Reference | Used for |
|---|-----------|----------|
| 1 | Ponemon Institute, *2025 Cost of Insider Risks* | Motivation ($17.4M insider-threat cost) |
| 22–25 | D. Wang et al. / Gong et al., IEEE TDSC 2018–2025 | How to write a threat model |
| 32 | Arthur & Vassilvitskii, *k-means++*, SODA 2007 | Clustering plot (Fig. 7) |
