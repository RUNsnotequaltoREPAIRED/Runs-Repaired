import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/01ffbb96fbe7b533ac6e4e340498b2cfb8c34586.p', 'rb'))
if isinstance(data.get('rate', None), np.ndarray):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
elif isinstance(data.get('rate', None), (list, tuple)):
    data['rate'] = float(data['rate'][0])
tensorflow.keras.layers.SpatialDropout1D(**data)