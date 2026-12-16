import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (int, float, np.integer, np.floating)):
        rate = float(rate)
        if not np.isfinite(rate):
            rate = 0.5
        rate = min(max(rate, 0.0), 1.0)
        data['rate'] = rate
    else:
        data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)