# Upgrade the evaluation pipeline

These fictional before and after snapshots demonstrate a proposed scikit-learn
1.3.2 to 1.8.0 upgrade. They are static analysis inputs. The snapshots are never executed.
Compare them from the root folder of the repository:

```sh
devresolve check --before samples/upgrade-evaluation-pipeline/before --after samples/upgrade-evaluation-pipeline/after --prior 1.3.2 --target 1.8.0
```

The proposed edit includes correct replacements, three silent behavior changes,
one remaining legacy argument, a dynamic value and a list in which
two calls are hard to match.
