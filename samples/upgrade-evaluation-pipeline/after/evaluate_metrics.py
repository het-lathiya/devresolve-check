from sklearn.metrics import mean_squared_error, root_mean_squared_error


def calculate_metrics(actual, predicted, use_squared):
    # Proposed migration: some edits preserve intent while others change it.
    rmse_lost = mean_squared_error(actual, predicted)
    rmse_fixed = root_mean_squared_error(actual, predicted)
    mse_fixed = mean_squared_error(actual, predicted)
    ordinary_mse = mean_squared_error(actual, predicted)
    dynamic_measure = mean_squared_error(actual, predicted)
    comparable_metrics = [
        mean_squared_error(actual, predicted),
        root_mean_squared_error(actual, predicted),
    ]
    return rmse_lost, rmse_fixed, mse_fixed, ordinary_mse, dynamic_measure, comparable_metrics
