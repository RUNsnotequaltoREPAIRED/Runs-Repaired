import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cf359c1a7efd7a028763cbe45549ecfb4d362df7.p', 'rb'))

# Sanitize the `rate` argument so it is a valid float in [0, 1).
if 'rate' in data:
    rate = np.asarray(data['rate'], dtype=np.float64).ravel()
    rate = float(rate[0]) if rate.size > 0 else 0.0
    if not np.isfinite(rate):
        rate = 0.0
    data['rate'] = float(min(max(rate, 0.0), 0.999))

tensorflow.keras.layers.Dropout(**data)