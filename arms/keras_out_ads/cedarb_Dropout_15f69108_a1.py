import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = float(rate.reshape(-1)[0]) if rate.size > 0 else 0.0
    elif isinstance(rate, (list, tuple)):
        rate = float(np.asarray(rate).reshape(-1)[0]) if len(rate) > 0 else 0.0
    else:
        rate = float(rate)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)