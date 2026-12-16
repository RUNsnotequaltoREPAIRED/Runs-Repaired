import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/cf70482fd40bead1040ae26c1a3b4cf1050f6b89.p', 'rb'))

if 'name' in data and data['name'] is not None:
    name = data['name']
    if not isinstance(name, str):
        name = str(name)
    data['name'] = name.replace('/', '_')

tensorflow.keras.layers.Layer(**data)