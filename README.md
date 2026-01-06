# Matrix Factorization Recommender System

This repository implements a collaborative filtering recommender system using matrix factorization trained with stochastic gradient descent (SGD).

The project evaluates both rating prediction accuracy and Top-K ranking quality, demonstrating common tradeoffs in recommender systems such as precision–recall balance and model capacity control.

---

## Dataset

- MovieLens 100K
- 100,000 ratings
- Explicit feedback (ratings for each movie)

Dataset source:  
https://grouplens.org/datasets/movielens/100k/

---

## Model Overview

Each user and item is represented by a low-dimensional latent vector:

\[
\hat{r}_{u,i} = \mathbf{p}_u^\top \mathbf{q}_i
\]

Where:
- \( \mathbf{p}_u \in \mathbb{R}^K \) is the user embedding
- \( \mathbf{q}_i \in \mathbb{R}^K \) is the item embedding
- \( K \) is the latent dimension

### Optimization
- Loss: Mean Squared Error (MSE)
- Optimizer: Stochastic Gradient Descent (SGD)
- Regularization: L2
- Initialization: Gaussian

---

## Training Configuration

| Parameter | Value |
|--------|-------|
| Latent dimension (K) | 50 |
| Learning rate | 0.01 |
| Regularization | 0.1 |
| Epochs | 150 |
| Train/Test split | 60% / 40% |
| Random seed | 48840 |

---

## Evaluation Metrics

### Rating Prediction
- Test RMSE

### Ranking Quality (Top-K)
Evaluated by recommending unseen items only, using held-out test interactions as ground truth.

- Hit Rate@K – fraction of users with ≥1 relevant item in Top-K
- Precision@K – fraction of Top-K items that are relevant
- Recall@K – fraction of relevant items recovered in Top-K

---

## Results

### Final Performance

| Metric | Value |
|-----|------|
| Test RMSE | 0.9477 |
| Hit Rate@10 | 0.5801 |
| Precision@10 | 0.1324 |
| Recall@10 | 0.0330 |

### Interpretation

- The model achieves strong ranking performance, with over 58% of users seeing at least one relevant item in their Top-10 recommendations.
- Results are competitive with basic matrix-factorization baselines on MovieLens-100K.
