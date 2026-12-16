import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/361381e732859216bf5380d280b6e3e404d1157c.p', 'rb'))

if 'name' in data and isinstance(data['name'], str):
    data['name'] = data['name'].replace('/', '_')

tensorflow.keras.layers.Layer(**data)