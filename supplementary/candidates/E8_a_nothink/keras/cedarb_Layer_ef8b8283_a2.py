import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ef8b8283223e514500993b4d2331aea0a944c53a.p', 'rb'))

if 'name' in data and isinstance(data['name'], str):
    # Sanitize the layer name: keep only alphanumeric characters, underscores, and dashes
    data['name'] = ''.join(ch for ch in data['name'] if ch.isalnum() or ch in ('_', '-'))

tensorflow.keras.layers.Layer(**data)