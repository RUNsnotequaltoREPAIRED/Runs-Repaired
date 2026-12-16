import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c9f7cf6334a5425bacddcc89660e3b654df2f8ca.p', 'rb'))
if 'name' in data and isinstance(data['name'], str) and '/' in data['name']:
    data['name'] = data['name'].replace('/', '_')
tensorflow.keras.layers.Layer(**data)