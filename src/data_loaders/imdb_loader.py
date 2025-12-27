from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

# central TF log suppression
import src.config

def load_imdb_dataset(test_size=0.2, num_words=20000, maxlen=500):
    (X, y), _ = imdb.load_data(num_words=num_words)
    X = pad_sequences(X, maxlen=maxlen)
    return train_test_split(X, y, test_size=test_size, random_state=42)