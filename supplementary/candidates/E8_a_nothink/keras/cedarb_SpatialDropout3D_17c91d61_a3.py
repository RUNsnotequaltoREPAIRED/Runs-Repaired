import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (int, float)) and not (0 <= data['rate'] < 1):
    data['rate'] = min(max(float(data['rate']), 0.0), 0.99)
tensorflow.keras.layers.SpatialDropout3D(**data)