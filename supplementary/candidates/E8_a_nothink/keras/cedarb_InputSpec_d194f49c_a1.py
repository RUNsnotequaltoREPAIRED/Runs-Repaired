import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/d194f49c8bdf7057d5389b355824d9c11758edfc.p', 'rb'))

# Sanitize invalid complex entries: cast numeric values to valid shape entries
def sanitize(value):
    if isinstance(value, (np.complex128, np.complex64, complex)):
        return abs(int(np.real(value))) % 32
    if isinstance(value, (np.floating, float)):
        return abs(int(value)) % 32
    if isinstance(value, (np.integer, int)):
        return abs(int(value))
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value

data = {k: sanitize(v) for k, v in data.items()}

tensorflow.keras.layers.InputSpec(**data)