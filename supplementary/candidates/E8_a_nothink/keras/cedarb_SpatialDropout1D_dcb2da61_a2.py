import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (int, float)):
    data['rate'] = float(data['rate'])
    if not (0 <= data['rate'] <= 1):
        data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)