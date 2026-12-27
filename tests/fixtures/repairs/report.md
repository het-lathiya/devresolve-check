# DevResolve comparison

- Upgrade: scikit-learn 1.3.2 to 1.8.0
- Status: partial, some code was not analysed
- Calls: 1 changed, 1 undecided, 1 documented, 1 preserved
- Catalog: 4f7d5170163cc3c5d183a72618de7db8e07a5040fcd332f602ea237b4d5e043b

## Changed: 1

### 1. model.py, line 5, column 9, sklearn.cluster.KMeans

- **Before:** model.py, line 5, column 9, sklearn.cluster.KMeans, n\_init is not set
- **After:** model.py, line 5, column 9, sklearn.cluster.KMeans, n\_init is 'auto'
- **Edited:** yes
- **Reason:** Saved runs of exactly this edit show another behaviour.
- **Basis:** Verified by saved comparison runs: 08ece5a8177eb42d, 1cd64478ef311442, 5b3843364c2fbca3.
- **Catalog entries:** kmeans-n-init-init-default

## Undecided: 1

### 1. model.py, line 7, column 9, sklearn.metrics.mean\_squared\_error

- **Before:** model.py, line 7, column 9, sklearn.metrics.mean\_squared\_error, squared has another value
- **After:** model.py, line 7, column 9, sklearn.metrics.mean\_squared\_error, squared is not set
- **Edited:** yes
- **Reason:** A relevant argument is not a literal value that was tested.
- **Catalog entries:** mean-squared-error-squared

## Documented, not verified: 1

### 1. model.py, line 6, column 7, sklearn.manifold.TSNE

- **Before:** model.py, line 6, column 7, sklearn.manifold.TSNE, max\_iter is not set, n\_iter has another value
- **After:** model.py, line 6, column 7, sklearn.manifold.TSNE, max\_iter has another value, n\_iter is not set
- **Edited:** yes
- **Reason:** The documentation says that this keeps the behaviour. No saved run confirms it.
- **Basis:** Only documented. No saved run confirms it.
- **Catalog entries:** parameter-removed-sklearn-manifold-tsne-n-iter

## Preserved: 1

### 1. model.py, line 4, column 10, sklearn.cluster.KMeans

- **Before:** model.py, line 4, column 10, sklearn.cluster.KMeans, n\_init is not set
- **After:** model.py, line 4, column 10, sklearn.cluster.KMeans, n\_init is 10
- **Edited:** yes
- **Reason:** Saved runs give the same result before and after exactly this edit.
- **Basis:** Verified by saved comparison runs: 302ae066111c893f, 4c005be87c428f2e, 682c879c32566159, e4f19bb851af49d0.
- **Catalog entries:** kmeans-n-init-init-default

## Other files that differ or were not compared: 0

No other file to report.

## Not analysed: 2

### 1. notes.ipynb, cell 1, line 1

- **Copy:** before
- **Reason:** The notebook cell is not plain Python.
- **Detail:** The cell could not be parsed as Python.

### 2. notes.ipynb, cell 1, line 1

- **Copy:** after
- **Reason:** The notebook cell is not plain Python.
- **Detail:** The cell could not be parsed as Python.

## Cited catalog entries: 3

### 1. kmeans-n-init-init-default

- **Change:** default changed, the default changed
- **In 1.3.2:** Runs 10 initialisations and keeps the best one.
- **In 1.8.0:** Runs one initialisation. The inertia was higher on three of four tested datasets, by 4 to 7 percent on average over 60 seeds, and equal on well separated clusters.
- **Action:** Set n\_init=10 to keep the earlier number of initialisations.

### 2. mean-squared-error-squared

- **Change:** removed, the call breaks
- **In 1.3.2:** squared=True returns the mean of the squared errors and squared=False returns its root, averaged over outputs.
- **In 1.8.0:** Any value of squared raises a TypeError, because the parameter no longer exists.
- **Action:** For squared=False call sklearn.metrics.root\_mean\_squared\_error without squared. For squared=True leave the keyword out. If squared is a variable, choose between the two functions by its value. Do not only drop squared=False, which returns the squared error.

### 3. parameter-removed-sklearn-manifold-tsne-n-iter

- **Change:** renamed, not tested
- **In 1.3.2:** n\_iter sets the maximum number of iterations.
- **In 1.8.0:** The parameter n\_iter no longer exists, so a call that passes it by name fails.
- **Action:** Pass the same number as max\_iter.

## Coverage

| Measure | Count |
| --- | ---: |
| Files inspected before the edit | 2 |
| Files inspected after the edit | 2 |
| Checked calls before the edit | 4 |
| Checked calls after the edit | 4 |
| Matched calls that were edited | 4 |
| Matched calls that were not edited | 0 |
| Unedited calls that meet no listed change | 0 |
| Other lines that were edited, added, removed or moved, not judged | 0 |
| Calls to functions that are not in the catalog | 0 |
| Other files that were changed, added or removed, not judged | 0 |
| Other files that could not be compared | 0 |
| Other files that are equal in both copies | 0 |

## Please note

- Preserved means that saved runs of exactly this edit, or of this unedited call, agree on their inputs. Other inputs can still differ.
- Documented means that only the documentation says so. No saved run confirms it.
- For KMeans and k_means, preserved means the same groups, not always the same group numbers. With more groups than different rows, when both versions give a ConvergenceWarning, the numbers of equal groups, the order of the centres and n_iter_ can differ. Code of the project that may use them gets undecided instead.
- An edited call that no evidence covers is listed as undecided, never as preserved.
- Code outside scikit-learn calls is counted but not judged. An alias of an object, a factory that makes it and a setting from another file are followed by their names only. Not followed: an unchanged decorator, a changed caller, a module that is patched in an unusual way, code in a text for exec or eval, and objects that were saved to a file. Test the project before the upgrade.
- When two folders are compared, files other than Python and notebooks are compared by content only. One that was changed, added or removed is named, and its effect is not judged. Text files such as .md, .rst and .txt are taken as documentation, so a setting in one of them is not seen. Requirements and constraints files count.
- The inspected code was only read. It was never imported or run.
- Notebook cells are counted from the top, text cells included.
