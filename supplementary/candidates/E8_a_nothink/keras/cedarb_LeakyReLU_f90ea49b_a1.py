import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))
if data.get('negative_slope', None) is not None and data['negative_slope'] < 0:
    data['negative_slope'] = abs(float(data['negative_slope']))
tensorflow.keras.layers.LeakyReLU(**data)