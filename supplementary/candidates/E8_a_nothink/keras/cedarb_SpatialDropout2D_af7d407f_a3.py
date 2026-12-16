import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/af7d407fc793c6a4c8f99a7e4b9694c60346975d.p', 'rb'))
rate = data.get('rate', 0.5)
try:
    r = float(rate)
except (TypeError, ValueError):
    r = 0.5
if not (np.isfinite(r) and 0.0 <= r < 1.0):
    r = 0.5
data['rate'] = r
tensorflow.keras.layers.SpatialDropout2D(**data)