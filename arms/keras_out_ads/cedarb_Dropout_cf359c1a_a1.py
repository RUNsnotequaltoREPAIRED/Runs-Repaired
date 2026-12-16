import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cf359c1a7efd7a028763cbe45549ecfb4d362df7.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = float(rate[0]) if len(rate) > 0 else 0.5
    else:
        rate = float(rate)
    rate = max(0.0, min(1.0, rate))
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)