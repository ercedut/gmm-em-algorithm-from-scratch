Overview
This repository provides a reusable Gaussian Mixture Model implementation trained with Expectation-Maximization using pure numpy. It supports full, diagonal, and spherical covariances, multiple restarts, BIC or AIC model selection, CSV clustering, and optional visualizations. The CLI can be used for real datasets, and the library API mirrors common GMM workflows.

Mathematical derivation
Model definition
For data x in R^D, the Gaussian Mixture Model is
p(x) = sum_k pi_k N(x | mu_k, Sigma_k)
where pi_k >= 0 and sum_k pi_k = 1.

Complete-data likelihood with latent z
Introduce latent assignments z in {1, ..., K} with one-hot indicators z_{nk}. The complete-data likelihood is
p(X, Z | theta) = product_n product_k [pi_k N(x_n | mu_k, Sigma_k)]^{z_{nk}}

E-step responsibilities
Given current parameters theta, the posterior responsibility of component k for point n is

gamma_{nk} = pi_k N(x_n|mu_k,Sigma_k) / sum_j pi_j N(x_n|mu_j,Sigma_j)

M-step updates
Compute effective counts:
Nk = sum_n gamma_{nk}

Update mixture weights and means:
pi_k = Nk / N
mu_k = (1/Nk) sum_n gamma_{nk} x_n

Full covariance:
Sigma_k = (1/Nk) sum_n gamma_{nk} (x_n - mu_k)(x_n - mu_k)^T + reg_eps I

Diagonal covariance:
Sigma_k = diag( (1/Nk) sum_n gamma_{nk} (x_n - mu_k)^2 + reg_eps )

Spherical covariance:
Sigma_k = (1/(Nk D)) sum_n gamma_{nk} ||x_n - mu_k||^2 + reg_eps

Log-likelihood and convergence
Observed-data log-likelihood:
L = sum_n log( sum_k pi_k N(x_n|mu_k,Sigma_k) )

EM alternates E-step and M-step. Each iteration increases (or leaves unchanged) the log-likelihood because the E-step constructs a tight lower bound and the M-step maximizes it with respect to parameters. Convergence is detected when the relative or absolute improvement falls below tol or when max_iter is reached.

Practical usage
Clustering a CSV

python -m src.cli --input data.csv --use-all-numeric --k 4 --standardize --n-init 5 --save-model model.npz

Select specific columns and impute missing values:

python -m src.cli --input data.csv --columns col1,col2,col3 --impute-mean --k 3 --plot

Model selection with BIC or AIC:

python -m src.cli --input data.csv --use-all-numeric --k-min 2 --k-max 10 --criterion bic --n-init 3 --plot

Save and load

python -m src.cli --demo-2d --k 3 --save-model model.npz

Then in Python:

from gmm_em.model import GaussianMixtureEM
model = GaussianMixtureEM.load("model.npz")

Anomaly detection recipe
Use score_samples as a density score. Fit a model on normal data, compute per-sample log densities, and choose a low percentile as a threshold. Points below the threshold can be flagged as anomalies.

CLI options
python -m src.cli --help

Options include:
--demo-2d
--input
--output
--columns
--use-all-numeric
--dropna
--impute-mean
--standardize
--k
--k-min
--k-max
--criterion
--covariance-type
--covariance-types
--n-init
--max-iter
--tol
--reg-eps
--seed
--init
--plot
--save-model
--reports-dir

Notes on numerical stability
Responsibilities are computed in log-space with log-sum-exp. Gaussian log densities use Cholesky decomposition and linear solves instead of explicit inverses. Covariances are regularized with reg_eps to avoid singular matrices, and near-empty components are reinitialized to prevent degeneracy.

Example output
python -m src.cli --demo-2d --k 3 --plot

final iterations: 18
final log-likelihood: -2382.193827
covariance_type: full
