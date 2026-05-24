from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

def build_lstm_model(input_shape):

    model = Sequential()

    model.add(
        LSTM(
            128,
            return_sequences=True,
            input_shape=input_shape
        )
    )

    model.add(Dropout(0.2))

    model.add(
        LSTM(
            64,
            return_sequences=False
        )
    )

    model.add(Dropout(0.2))

    model.add(Dense(32, activation='relu'))

    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mean_squared_error',
        metrics=['mae']
    )

    return model