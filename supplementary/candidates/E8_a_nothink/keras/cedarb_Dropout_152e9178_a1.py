import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/152e917867c211aae3b59ae07791c9f7ffe99a98.p', 'rb'))

fixed = {}
for k, v in data.items():
    if isinstance(v, np.ndarray):
        v = float(v.flatten()[0])
    elif isinstance(v, (list, tuple)) and len(v) > 0:
        v = v[0]
    fixed[k] = v

if 'rate' in fixed:
    fixed['rate'] = min(max(float(fixed['rate']), 0.0), 1.0)

tensorflow.keras.layers.Dropout(**fixed)