import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a0d2f1df48fa5713bed669d1468a1218e9db97aa.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate'])
    if rate.size > 1 or rate.ndim > 0:
        rate_val = float(np.clip(rate.ravel()[0], 0.0, 1.0))
    else:
        rate_val = float(np.clip(rate.item(), 0.0, 1.0))
    data['rate'] = rate_val

tensorflow.keras.layers.SpatialDropout1D(**data)