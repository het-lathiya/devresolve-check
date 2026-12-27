from sklearn.metrics import mean_squared_error


def calculate_metrics(actual, predicted, use_squared):
    rmse_lost = mean_squared_error(actual, predicted, squared=False)
    rmse_fixed = mean_squared_error(actual, predicted, squared=False)
    mse_fixed = mean_squared_error(actual, predicted, squared=True)
    ordinary_mse = mean_squared_error(actual, predicted)
    dynamic_measure = mean_squared_error(actual, predicted, squared=use_squared)
    comparable_metrics = [
        mean_squared_error(actual, predicted, squared=False),
        mean_squared_error(actual, predicted, squared=True),
    ]
    return rmse_lost, rmse_fixed, mse_fixed, ordinary_mse, dynamic_measure, comparable_metrics
