import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cf359c1a7efd7a028763cbe45549ecfb4d362df7.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    rate_val = float(np.asarray(data['rate'], dtype=np.float64).ravel()[0])
    rate_val = min(max(rate_val, 0.0), 0.999)
    data['rate'] = rate_val
tensorflow.keras.layers.Dropout(**data)