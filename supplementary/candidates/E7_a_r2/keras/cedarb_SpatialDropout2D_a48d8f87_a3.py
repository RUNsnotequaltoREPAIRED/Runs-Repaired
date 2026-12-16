import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/a48d8f87c570ddd6ff121775ebf4ffdc9b42964c.p', 'rb'))

if 'rate' in data:
    rate_val = data['rate']
    if isinstance(rate_val, (np.ndarray, list, tuple)):
        rate_val = np.asarray(rate_val).flatten()[0]
    data['rate'] = min(max(float(rate_val), 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout2D(**data)