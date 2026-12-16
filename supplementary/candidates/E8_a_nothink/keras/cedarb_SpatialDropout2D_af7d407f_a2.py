import pickle
import numpy as np
import tensorflow

try:
    data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/af7d407fc793c6a4c8f99a7e4b9694c60346975d.p', 'rb'))
except Exception:
    data = {}

# Sanitize the rate argument so it is a valid float between 0 and 1
if 'rate' in data and isinstance(data['rate'], (int, float, np.floating)):
    rate = float(data['rate'])
    if not (np.isfinite(rate) and 0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout2D(**data)