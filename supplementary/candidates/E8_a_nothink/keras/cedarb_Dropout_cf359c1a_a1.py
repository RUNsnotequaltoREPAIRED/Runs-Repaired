import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cf359c1a7efd7a028763cbe45549ecfb4d362df7.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = float(data['rate'][0])
if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 1.0)
tensorflow.keras.layers.Dropout(**data)