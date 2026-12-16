import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))

# Flatten any array-valued arguments to scalars where needed
def _scalarize(v):
    if isinstance(v, np.ndarray) and v.size == 1:
        return v.item()
    return v

data = {k: _scalarize(v) for k, v in data.items()}

rate = data.get('rate', 0.5)
if isinstance(rate, np.ndarray):
    rate = float(np.asarray(rate).reshape(-1)[0])
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)