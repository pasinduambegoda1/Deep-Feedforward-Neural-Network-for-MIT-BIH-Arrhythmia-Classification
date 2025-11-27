# ❤️ Deep Feedforward Neural Network for MIT-BIH Arrhythmia Classification  
### A Full Pipeline for Data Understanding, Model Construction, Training, Regularization & Embedding Analysis

This repository contains the complete workflow for building, training, evaluating, and analysing a **fully connected deep neural network** for arrhythmia classification on the **MIT-BIH Arrhythmia dataset**.  
All work is based on the classification problem described in the paper:

> *Harnessing Artificial Intelligence for Secure ECG Analytics at the Edge for Cardiac Arrhythmia Classification*

---

# 🟦 Task 1 — Construct a Forward Neural Network

## 📌 Task 1.1 Understanding the Dataset

### ✔ Dataset Description  
The MIT-BIH Arrhythmia dataset contains ECG beat segments labelled with heartbeat types.  
The target classes (modify based on your exact labels) typically include:

- Normal (N)
- Left/Right Bundle Branch Block (LBBB/RBBB)
- Premature Ventricular Contraction (PVC)
- Atrial Premature Beats (APB)
- Ventricular Escape Beat (VEB)
- Others depending on preprocessing

Each sample is represented as a 1-D ECG waveform segment extracted around an R-peak.

### ✔ Observed Class Patterns  
(Example patterns—replace with your findings)
- Normal beats show stable morphology and steady R-R intervals  
- Ventricular abnormalities have widened QRS complexes  
- Atrial abnormalities show distortions near P-waves  

These affect classification difficulty:
- Some classes are visually similar → increased misclassification risk  
- PVC beats stand out clearly → easier to detect  
- Minority classes introduce imbalance → biased gradient updates  

### ✔ Data Types & Required Preprocessing  
- Raw ECG: **float values**  
- Target labels: **categorical integers**  
- Preprocessing steps:
  - Normalization (zero mean, unit variance)
  - Noise handling
  - Segmentation / reshaping to fixed length
  - Train/val/test split  

Rationale:  
Consistent scaling improves gradient stability and model convergence.

### ✔ Dataset Split  
Example (use your actual numbers):
- **Train:** 70%  
- **Validation:** 15%  
- **Test:** 15%  

Report exact counts based on your dataset.

---

## 🧱 Task 1.2 Model Architecture — Fully Connected Neural Network

### ✔ Input Layer  
- **Input size:** Length of ECG segment (e.g., 187 samples)  
- **Reshaping:** Flatten 1-D beat segment into a vector → required for dense layers

### ✔ Hidden Layers  
A sample architecture (modify using your actual choices):

| Layer | Nodes | Activation | Purpose |
|-------|--------|-------------|----------|
| Dense 1 | 256 | ReLU | Learns high-level waveform structure |
| Dense 2 | 128 | ReLU | Captures class-specific morphology |
| Dense 3 | 64 | ReLU | Reduces dimension, avoids overfitting |

Justification:
- ReLU improves gradient flow  
- Multiple layers help capture non-linear ECG patterns  
- Depth balances complexity vs. generalization  

### ✔ Output Layer  
- **Nodes:** equal to number of classes (e.g., 5)  
- **Activation:** Softmax  
- **Reason:** Produces class probabilities for multi-class classification  

### ✔ Model Summary  
Generated using `torchsummary` or similar tools (insert your plot/screenshot here).

---

## 🏋️ Task 1.3 Training the Model

### ✔ Loss Function  
- **CrossEntropyLoss**  
Reason: Designed for multi-class classification; combines softmax + negative log-likelihood.

### ✔ Evaluation Metrics  
Accuracy is insufficient alone, so we also compute:
- Precision  
- Recall  
- F1-Score  
These provide clearer insights under class imbalance.

### ✔ Optimizer & Hyperparameters  
- **Optimizer:** Adam  
- **Batch size:** (your value)  
- **Epochs:** (your value)  
- **Learning rate:** e.g., 0.001  
- **Optional:** LR scheduler or momentum

Justification:
- Adam adapts learning rates per parameter  
- Works well for noisy ECG data  
- LR schedule improves late-stage convergence  

### ✔ Training Curve  
Include:
- Loss vs Epoch  
- Accuracy vs Epoch  
- Validation performance  

Stopping criterion may be:
- Early stopping  
- Validation loss plateau  

---

# 🟩 Task 2 — Improving the Model

## 📊 Task 2.1 Training Visualisation

Visualised using **TensorBoard**:
- Loss curves  
- Accuracy curves  
- Weight histograms  

### ✔ Overfitting / Underfitting Check  
Look for:
- Training loss ↓ but validation loss ↑ → **overfitting**  
- Both losses high → **underfitting**  

Report the epoch where overfitting begins if observed.

---

## 🔧 Task 2.2 Regularisation Methods

Applied techniques:
- **Dropout** (e.g., 0.3)  
  - Prevents co-dependence of neurons  
- **Batch Normalisation**  
  - Smooths loss landscape & accelerates training
- **Learning Rate Scheduler**  
  - Improves final convergence  

### ✔ Comparison Before/After Regularisation  
Report improvements:
- Higher validation accuracy  
- Reduced overfitting  
- More stable training curves  

---

# 🟧 Task 3 — Analysing Learned Representations (UMAP)

The goal of this task is to visualise embeddings at different layers of the network to understand how separability emerges.

### ✔ Steps
1. Select samples from multiple classes  
2. Extract layer outputs (embeddings)  
3. Apply UMAP to reduce dimensionality to 2D  
4. Plot coloured by class  

Include plots for:
- Input embeddings  
- Hidden layer 1  
- Hidden layer 2  
- Final hidden layer  
- Output logits  

---

## 🔍 Findings and Analysis

- **Early layers** may show entangled clusters (poor separation)  
- **Mid-layer embeddings** begin to separate into distinct class regions  
- **Final layers** show the clearest boundaries  

Questions answered:
- **Which layer shows best class separation?**  
- **Does separation improve with depth?**  
- **Any layer with degraded separability?** (Possible due to bottleneck layers)

### ✔ Interpretation  
- Good separation → model learns class-specific morphology  
- Poor separation → model struggles with ambiguous or minority classes  
- UMAP shows how the network transforms ECG signals into more discriminative feature spaces  

### ✔ Implications  
- Deeper layers provide more abstract representations  
- Dense networks can still learn separable embeddings even without convolution  
- Helps diagnose model weaknesses and guide architectural improvements

---

# 📂 Repository Structure

