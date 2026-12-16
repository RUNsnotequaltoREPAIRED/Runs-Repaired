import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/01ffbb96fbe7b533ac6e4e340498b2cfb8c34586.p', 'rb'))

data = dict(data)

if 'rate' in data:
    rate = data['rate']
    if hasattr(rate, 'tolist'):
        rate = rate.tolist()
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = np.array(rate).flatten()[0]
    data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**data)