import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/cf70482fd40bead1040ae26c1a3b4cf1050f6b89.p', 'rb'))
if 'name' in data:
    data['name'] = ''.join(c for c in str(data['name']) if c.isalnum() or c in '_-.') or 'layer'
tensorflow.keras.layers.Layer(**data)