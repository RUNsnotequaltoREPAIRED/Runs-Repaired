import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b1c9145a848d698e3ce4919fef8ab0466266e47b.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    rate = np.asarray(data['rate'])
    if rate.ndim > 0:
        data['rate'] = float(rate.ravel()[0])
tensorflow.keras.layers.SpatialDropout2D(**data)