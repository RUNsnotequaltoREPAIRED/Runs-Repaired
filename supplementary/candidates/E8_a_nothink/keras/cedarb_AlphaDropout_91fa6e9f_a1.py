import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/91fa6e9fa9ae649139e586dd92dbf7c72a559d70.p', 'rb'))

if 'noise_shape' in data and data['noise_shape'] is not None:
    ns = data['noise_shape']
    if isinstance(ns, (list, tuple, np.ndarray)):
        data['noise_shape'] = [int(d) for d in np.asarray(ns).ravel()]

tensorflow.keras.layers.AlphaDropout(**data)