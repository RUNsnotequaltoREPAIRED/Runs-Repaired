import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = float(data['rate'])
    if not (0.0 <= rate <= 1.0):
        rate = float(np.clip(rate, 0.0, 0.99))
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)