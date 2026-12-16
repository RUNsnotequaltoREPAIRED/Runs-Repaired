import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/cf70482fd40bead1040ae26c1a3b4cf1050f6b89.p', 'rb'))

if 'name' in data and isinstance(data['name'], str):
    sanitized = data['name'].replace('/', '_')
    if not sanitized or not sanitized.strip('_') or not all(c.isalnum() or c == '_' for c in sanitized):
        sanitized = 'layer'
    data['name'] = sanitized

tensorflow.keras.layers.Layer(**data)