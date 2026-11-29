```
MATLAB implementation for the paper:
> Rongmei Liang, Xiaofei Wu, Zhimin Zhang.
> Linearized alternating direction method of multipliers for elastic-net support vector machines.
> Pattern Recognition, Volume 148, 2024, Article 110134.

This solver supports six different loss functions under the elastic-net regularized SVM framework.
The linearized ADMM (LADMM) is adopted, equipped with adaptive penalty parameter update and primal-dual residual stopping criteria.

## File structure
```

©À©¤©¤ main_ladmm_ensvm.m       % Main script: data loading, train/test split, prediction, evaluation and plotting
©À©¤©¤ ladmm_ensvm.m            % Core LADMM iteration function
©À©¤©¤ power_eig.m              % Power iteration to estimate the maximum eigenvalue
©À©¤©¤ prox_loss.m              % Proximal operator for six loss functions
©À©¤©¤ compute_obj_ensvm.m      % Compute full primal objective value
©À©¤©¤ eval_loss.m              % Evaluate scalar loss value
©À©¤©¤ X.txt                    % Feature matrix, each row corresponds to one sample
©À©¤©¤ Y.txt                    % Label vector with entries +1 / -1

## Supported loss types
| `loss_type` | Loss description |
|---|---|
| `drsvm` | Standard hinge loss |
| `shsvm` | Squared hinge loss |
| `hhsvm` | Huberized hinge loss |
| `lesvm` | Asymmetric least-squares loss |
| `pesvm` | Pinball loss |
| `hpsvm` | Huberized pinball loss |

## Requirements
- MATLAB (Statistics and Machine Learning Toolbox required for `cvpartition`)
- `X.txt`: numeric feature matrix
- `Y.txt`: binary labels `+1` / `-1`

## Hyperparameters
| Parameter | Description |
|---|---|
| `lambda1` | L1 regularization coefficient, induces sparsity |
| `lambda2` | L2 regularization coefficient, stabilizes the solution |
| `mu` | Initial augmented Lagrangian penalty parameter (adaptive) |
| `tau_loss` | Quantile / asymmetry parameter for pinball and LS-asymmetric loss |
| `delta` | Huber width for huberized losses |
| `tol` | Stopping tolerance for primal and dual residuals |
| `max_iter` | Maximum iteration number |

## How to run
Place all `.m` files and data files in the same MATLAB working directory, then execute:
```matlab
main_ladmm_ensvm