import numpy as np

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

from data_pipeline import load_stock_data
from model import build_lstm_model

from visualization import plot_training_loss
from visualization import plot_predictions

# LOAD DATA

X_train, X_test, y_train, y_test, scaler = load_stock_data()

# BUILD MODEL

model = build_lstm_model(
    (X_train.shape[1], X_train.shape[2])
)

# TRAIN MODEL

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# TRAINING LOSS CURVE

plot_training_loss(history)

# PREDICTIONS

predictions = model.predict(X_test)

predictions = predictions.flatten()

# METRICS

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

mae = mean_absolute_error(
    y_test,
    predictions
)

mape = np.mean(
    np.abs((y_test - predictions) / y_test)
) * 100

print(f'RMSE: {rmse}')

print(f'MAE: {mae}')

print(f'MAPE: {mape}')

# VISUALIZATION

plot_predictions(y_test, predictions)

# SAVE MODEL

model.save('models/stock_lstm_model.h5')

print('Model saved successfully')