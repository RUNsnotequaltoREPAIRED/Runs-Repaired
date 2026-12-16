import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        rate = np.asarray(rate, dtype=float).ravel()
        valid = rate[(rate >= 0) & (rate <= 1)]
        if valid.size > 0:
            data['rate'] = float(valid[0])
        else:
            data['rate'] = float(np.clip(rate[0], 0.0, 1.0))

tensorflow.keras.layers.SpatialDropout3D(**data)