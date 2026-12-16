import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/a48d8f87c570ddd6ff121775ebf4ffdc9b42964c.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(np.ravel(data['rate'])[0])
elif 'rate' in data and isinstance(data['rate'], (list, tuple)):
    data['rate'] = float(np.ravel(data['rate'])[0])
tensorflow.keras.layers.SpatialDropout2D(**data)