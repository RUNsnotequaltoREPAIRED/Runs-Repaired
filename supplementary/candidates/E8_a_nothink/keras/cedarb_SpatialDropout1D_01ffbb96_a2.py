import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/01ffbb96fbe7b533ac6e4e340498b2cfb8c34586.p', 'rb'))
if 'rate' in data:
    try:
        data['rate'] = float(data['rate'])
    except (TypeError, ValueError):
        data['rate'] = 0.5
    if not (0.0 <= data['rate'] <= 1.0):
        data['rate'] = min(max(data['rate'] / 100.0, 0.0), 1.0)
        if data['rate'] == 0.0:
            data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)