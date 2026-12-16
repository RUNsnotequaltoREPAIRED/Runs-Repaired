import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cbaf20a4386f7ee729a0fd18f35a122f45187590.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    if not np.isfinite(rate):
        rate = 0.5
    rate = min(max(rate, 0.0), 0.999)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)