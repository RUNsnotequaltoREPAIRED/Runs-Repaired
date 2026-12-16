import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/fbe1dd3c477d9e4390fded8a255ca301aae91e48.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        if rate.size == 0:
            rate = 0.0
        elif rate.size == 1:
            rate = rate.item()
        else:
            rate = rate.reshape(-1)[0].item()
    elif isinstance(rate, (list, tuple)):
        rate = rate[0] if len(rate) > 0 else 0.0
    data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout3D(**data)