import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/120ff903b80797df9e11d28eee2abbd81dab4a54.p', 'rb'))
if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
elif isinstance(data.get('rate'), (list, tuple)):
    data['rate'] = float(data['rate'][0])
tensorflow.keras.layers.SpatialDropout1D(**data)