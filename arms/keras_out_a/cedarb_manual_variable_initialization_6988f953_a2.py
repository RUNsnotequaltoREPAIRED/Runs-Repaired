import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))

if 'value' in data:
    v = data['value']
    if isinstance(v, np.ndarray):
        v = bool(np.ravel(v)[0])
    elif isinstance(v, (list, tuple)) and len(v) > 0:
        v = bool(v[0])
    data['value'] = v

tensorflow.keras.backend.manual_variable_initialization(**data)