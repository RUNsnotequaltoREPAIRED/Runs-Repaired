import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/49f36d1fe87e3adba5984b124423517fe3574fe4.p'
data = pickle.load(open(path, 'rb'))

if 'name' in data and data['name'] is not None:
    name = data['name']
    if not isinstance(name, str):
        name = str(name)
    name = name.replace('/', '_')
    if not name:
        name = 'layer'
    data['name'] = name

tensorflow.keras.layers.Layer(**data)