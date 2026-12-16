import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))
def _scalarize(v):
    if isinstance(v, np.ndarray):
        return bool(np.all(v)) if v.size > 1 else bool(v.reshape(-1)[0])
    if isinstance(v, (list, tuple)):
        return bool(np.all(np.array(v))) if len(v) > 1 else bool(v[0])
    return bool(v)
data = {k: _scalarize(v) for k, v in data.items()}
tensorflow.keras.backend.manual_variable_initialization(**data)
print("OK", data)