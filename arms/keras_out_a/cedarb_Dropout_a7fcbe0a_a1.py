import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/a7fcbe0aed493318ffeb275431538c0d39452d51.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = rate.flatten()[0]
    rate = float(rate)
    if rate < 0.0:
        rate = 0.0
    elif rate > 1.0:
        rate = 1.0
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)