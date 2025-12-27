from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

import src.config

def load_imdb_full(num_words=20000, maxlen=500):
    # Load IMDB dataset
    (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=num_words)

    # Pad sequences
    X_train = pad_sequences(X_train, maxlen=maxlen)
    X_test = pad_sequences(X_test, maxlen=maxlen)

    # Word index for decoding
    word_index = imdb.get_word_index()

    return (X_train, y_train), (X_test, y_test), word_index
