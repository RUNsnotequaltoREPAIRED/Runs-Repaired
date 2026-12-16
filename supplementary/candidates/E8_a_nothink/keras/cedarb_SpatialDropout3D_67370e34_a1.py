import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/67370e34960e8fa767cac24ea85da8080de9df15.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    try:
        rate = float(np.asarray(rate).reshape(-1)[0]) if np.asarray(rate).size > 0 else 0.5
    except Exception:
        rate = 0.5
    if not (0.0 < rate < 1.0):
        rate = min(max(rate, 0.0), 0.99)
        if rate == 0.0:
            rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout3D(**data)