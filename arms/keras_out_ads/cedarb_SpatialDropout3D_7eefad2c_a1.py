import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        rate = np.array(rate).flatten()
        if rate.size > 1:
            rate = rate[0]
        else:
            rate = rate.item()
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout3D(**data)