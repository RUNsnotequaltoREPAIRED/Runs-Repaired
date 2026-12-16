import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ab31a1e2edd01bfe3fc5783931d3e653fcf8a166.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (np.ndarray, np.generic, list, tuple)):
    data['rate'] = float(np.asarray(data['rate']).reshape(-1)[0])
tensorflow.keras.layers.SpatialDropout2D(**data)