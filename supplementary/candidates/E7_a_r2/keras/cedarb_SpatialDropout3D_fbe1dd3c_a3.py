import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/fbe1dd3c477d9e4390fded8a255ca301aae91e48.p', 'rb'))

if 'rate' in data:
    rate_val = data['rate']
    if isinstance(rate_val, np.ndarray):
        data['rate'] = float(rate_val.flatten()[0])
    elif isinstance(rate_val, (list, tuple)):
        data['rate'] = float(rate_val[0])

tensorflow.keras.layers.SpatialDropout3D(**data)