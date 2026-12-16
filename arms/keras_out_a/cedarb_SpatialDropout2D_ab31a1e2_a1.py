import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ab31a1e2edd01bfe3fc5783931d3e653fcf8a166.p', 'rb'))

rate = data.get('rate')
if rate is not None and isinstance(rate, np.ndarray):
    data['rate'] = float(np.asarray(rate).ravel()[0])

tensorflow.keras.layers.SpatialDropout2D(**data)