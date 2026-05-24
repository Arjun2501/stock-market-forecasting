import matplotlib.pyplot as plt

def plot_training_loss(history):

    plt.figure(figsize=(10,5))

    plt.plot(history.history['loss'])

    plt.title('Training Loss Curve')

    plt.xlabel('Epoch')

    plt.ylabel('Loss')

    plt.grid(True)

    plt.savefig('outputs/training_loss.png')

    plt.show()

def plot_predictions(actual, predictions):

    plt.figure(figsize=(14,6))

    plt.plot(actual, label='Actual Price')

    plt.plot(predictions, label='Predicted Price')

    plt.title('Actual vs Predicted Prices')

    plt.xlabel('Time')

    plt.ylabel('Price')

    plt.legend()

    plt.grid(True)

    plt.savefig('outputs/prediction_graph.png')

    plt.show()