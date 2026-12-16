import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cbaf20a4386f7ee729a0fd18f35a122f45187590.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = float(data['rate'])
    if not np.isfinite(rate):
        rate = 0.5
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)