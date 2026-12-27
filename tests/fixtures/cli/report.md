# DevResolve check

- Upgrade: scikit-learn 1.3.2 to 1.8.0
- Status: partial, some code was not analysed
- Catalog: 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff

## Findings: 2

### 1. metrics/évaluation.py, line 4, column 12, sklearn.metrics.mean\_squared\_error, parameter squared

- **Change:** removed, the call breaks
- **Condition met:** squared is False
- **In 1.3.2:** Returns the root mean squared error.
- **In 1.8.0:** The call fails because the parameter no longer exists.
- **Action:** Use sklearn.metrics.root\_mean\_squared\_error without squared.
- **Basis:** Verified by saved comparison runs: 2e0b04d86a9b1384.
- **Evidence:** 1.3.2, docstring, sklearn.metrics.mean\_squared\_error, section squared: If False, the function returns RMSE.
- **Catalog entry:** example-mse-squared-false

### 2. notebooks/groups.ipynb, cell 3, line 2, column 9, sklearn.cluster.KMeans, parameter n\_init

- **Change:** default changed, not tested
- **Condition met:** n\_init is not set
- **In 1.3.2:** Runs ten initialisations by default.
- **In 1.8.0:** Uses 'auto', which can run a single initialisation.
- **Action:** No recommended action.
- **Basis:** Only documented. No saved run confirms it.
- **Evidence:** 1.8.0, docstring, sklearn.cluster.KMeans, section n\_init: The default is 'auto'.
- **Catalog entry:** example-kmeans-n-init-default

## Not analysed: 4

### 1. build

- **Reason:** A build, vendor or generated folder with Python code was not read.
- **Detail:** The folder was not read.

### 2. legacy/broken.py

- **Reason:** The file or folder could not be read safely.
- **Detail:** The file could not be parsed.

### 3. metrics/évaluation.py, line 9, column 5, sklearn.metrics.mean\_squared\_error

- **Reason:** An argument that matters is not a fixed value, or it is a value that was not tested.
- **Detail:** The value of squared is not a known literal.
- **Catalog entries:** example-mse-squared-false

### 4. notebooks/groups.ipynb, cell 5

- **Reason:** The notebook cell is not plain Python.
- **Detail:** The cell starts with a cell magic.

## Coverage

| Measure | Count |
| --- | ---: |
| Files inspected | 2 |
| Files skipped | 1 |
| Folders excluded (environments, caches, version control) | 2 |
| Notebooks inspected | 1 |
| Notebook cells inspected | 4 |
| Calls checked against the catalog | 5 |
| Checked calls that meet no listed change | 2 |
| Calls to functions that are not in the catalog | 7 |

## Please note

- An empty result does not mean that a project is safe to upgrade.
- Only changes listed in the catalog are checked. Other calls can still behave differently.
- A verified change was observed on the inputs of its saved runs. Other inputs can behave differently.
- With more groups than different rows, KMeans and k_means can number equal groups differently on the two versions.
- The inspected code was only read. It was never imported or run.
- Notebook cells are counted from the top, text cells included.
