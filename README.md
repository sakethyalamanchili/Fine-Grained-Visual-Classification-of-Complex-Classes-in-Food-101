# Fine-Grained Visual Classification of Complex Classes in Food-101

## 📖 Project Overview

This research project addresses the **"Sim-to-Real" gap** in computational gastronomy. Standard food classification models trained on curated datasets often fail in real-world environments due to camera shake, poor lighting, and sensor noise.

This repository implements a robust **Transfer Learning Framework** to classify 12 complex, fine-grained food classes from the **Food-101 dataset**. By utilizing an **Inception V3** backbone and a novel **Stochastic Kernel Injection** pipeline, this model prioritizes structural invariance over texture bias, ensuring high robustness against environmental degradations.

### 🎯 Key Objectives

  * **Fine-Grained Classification:** Accurately distinguish between visually similar dishes (e.g., *Beef Carpaccio* vs. *Foie Gras*) characterized by high intra-class variance.
  * **Sim-to-Real Robustness:** Engineer a model resilient to common photographic artifacts like motion blur and low-light grain (Gaussian noise).
  * **Prevent Catastrophic Forgetting:** Deploy a Dual-Phase optimization strategy to effectively transfer ImageNet features without destroying pre-trained weights.

-----

## 🏗️ Technical Framework

### 1\. Architecture

  * **Backbone:** Inception V3 (Pre-trained on ImageNet).
  * **Feature Extraction:** Global Average Pooling (GAP) reduces spatial dimensions ($8 \times 8 \times 2048$) to a latent vector ($1 \times 2048$).
  * **Classification Head:** Custom Dense Layer (256 units, ReLU activation, L2 Regularization $\lambda=0.01$) + Softmax Output.

### 2\. Novelty: Stochastic Kernel Injection

To mitigate **Texture Bias**, we introduce a custom preprocessing layer that randomly injects **Gaussian Blur** ($5 \times 5$ kernel) with a 50% probability during training. This acts as a low-pass frequency filter, compelling the network to learn robust, shape-based geometric features rather than relying on fragile high-frequency textures.

### 3\. Dual-Phase Optimization

We implement a two-stage training regimen to ensure convergence stability:

  * **Phase 1 (Head Warmup):** Freeze backbone, train custom head with **Adam** ($\alpha=10^{-3}$) to align features.
  * **Phase 2 (Fine-Tuning):** Unfreeze top network layers, train with **SGD + Momentum** ($\alpha=10^{-4}$) to settle into flat minima for better generalization.

-----

## 📊 Dataset

We utilize a stratified subset of the **Food-101** dataset containing **12,000 images** (75% Train / 25% Validation).

| Structural Type | Classes | Difficulty |
| :--- | :--- | :--- |
| **Rigid / Geometric** | *French Fries, Pizza, Spaghetti Carbonara* | Low |
| **Composite / Distinct** | *Bibimbap, Sushi, Strawberry Shortcake* | Medium |
| **Rigid / Cylindrical** | *Spring Rolls, Cup Cakes* | Medium |
| **Amorphous / Texture** | *Beef Carpaccio, Foie Gras, Apple Pie, Garlic Bread* | **High** |

-----

## 📈 Results & Analysis

### Performance Metrics

  * **Validation Accuracy:** \~90.0%
  * **Validation Loss:** 0.3264

### Robustness Stress Test (Sim-to-Real)

We evaluated the model on degraded test sets to measure resilience.

| Stress Condition | Accuracy | Change vs Baseline | Insight |
| :--- | :--- | :--- | :--- |
| **Baseline (Clean)** | 84.4% | - | Reference performance. |
| **Gaussian Noise** | **87.5%** | **+3.1%** | **Anti-Fragility:** The model ignores high-frequency sensor grain. |
| **Low Contrast** | 84.4% | 0.0% | Invariant to intensity scaling. |
| **Motion Blur** | 78.1% | -6.2% | Sensitive to severe edge destruction. |

### Visualizations

  * **t-SNE Analysis:** Latent space projection confirms distinct semantic clusters for geometrically rigid classes (e.g., *French Fries*) while highlighting semantic overlap in texture-heavy classes (*Apple Pie* vs. *Garlic Bread*).
  * **Explainable AI (Grad-CAM):** Heatmaps validate that the model focuses on discriminative food components (e.g., pepperoni on pizza) rather than background context.
