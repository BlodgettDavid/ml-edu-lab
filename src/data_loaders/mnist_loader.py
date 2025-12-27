from tensorflow.keras.datasets import mnist

# central TF log suppression
import src.config

def load_mnist_dataset():
    # Load MNIST dataset
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Return in two tuples, consistent with TensorFlow's API
    return (X_train, y_train), (X_test, y_test)
