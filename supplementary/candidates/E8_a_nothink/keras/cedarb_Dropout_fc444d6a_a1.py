import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))

def _fix_rate(v):
    if isinstance(v, np.ndarray):
        v = float(np.ravel(v)[0])
    return v

for k in ('rate', 'noise_shape'):
    if k in data and data[k] is not None:
        try:
            data[k] = _fix_rate(data[k])
        except Exception:
            pass

# Convert any remaining array-valued args that must be scalars
for k, v in list(data.items()):
    if isinstance(v, np.ndarray) and v.size == 1:
        data[k] = v.item()

tensorflow.keras.layers.Dropout(**data)