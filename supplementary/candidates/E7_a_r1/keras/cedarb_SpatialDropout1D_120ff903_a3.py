import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/120ff903b80797df9e11d28eee2abbd81dab4a54.p', 'rb'))
if 'rate' in data:
    r = np.asarray(data['rate']).ravel()
    r = float(r[0]) if r.size > 0 else 0.5
    data['rate'] = min(max(r, 0.0), 1.0)
tensorflow.keras.layers.SpatialDropout1D(**data)