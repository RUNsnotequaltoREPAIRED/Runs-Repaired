import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/af7d407fc793c6a4c8f99a7e4b9694c60346975d.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (np.ndarray, list, tuple)):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
elif 'rate' in data:
    data['rate'] = float(data['rate'])

tensorflow.keras.layers.SpatialDropout2D(**data)