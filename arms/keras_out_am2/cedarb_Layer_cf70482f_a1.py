import pickle
import numpy as np
import tensorflow
import re
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/cf70482fd40bead1040ae26c1a3b4cf1050f6b89.p', 'rb'))
if 'name' in data and isinstance(data['name'], str):
    data['name'] = re.sub(r'[^a-zA-Z0-9_]', '', data['name'])
    if not data['name']:
        data['name'] = 'layer'
tensorflow.keras.layers.Layer(**data)