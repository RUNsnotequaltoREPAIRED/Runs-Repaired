import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))

# Sanitize arguments so they match Keras 3 expectations
if 'seed' in data and data['seed'] is not None:
    seed_value = data['seed']
    if isinstance(seed_value, np.ndarray):
        # Derive a valid integer seed from the array contents
        data['seed'] = int(abs(hash(seed_value.tobytes())) % (2**31 - 1))
    else:
        try:
            data['seed'] = int(seed_value)
        except (TypeError, ValueError):
            data['seed'] = None

if 'rate' in data and data['rate'] is not None:
    try:
        data['rate'] = float(data['rate'])
    except (TypeError, ValueError):
        data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)