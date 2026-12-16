import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e57b97729b45490a72886f4000637dbef0e936b9.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        data['rate'] = float(rate.reshape(-1)[0])
    elif isinstance(rate, (list, tuple)):
        data['rate'] = float(np.asarray(rate).reshape(-1)[0])
    else:
        data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)