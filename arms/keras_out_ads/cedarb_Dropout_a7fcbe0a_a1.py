import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/a7fcbe0aed493318ffeb275431538c0d39452d51.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = float(rate.reshape(-1)[0])
    elif isinstance(rate, (list, tuple)):
        rate = float(rate[0])
    else:
        rate = float(rate)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)