import pickle
import numpy as np
import tensorflow
import re
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/a082adccf2f19e3f4ba362404e3bdf7a792bcff9.p', 'rb'))
if 'name' in data and isinstance(data['name'], str):
    data['name'] = re.sub(r'[^a-zA-Z0-9_\-.]', '_', data['name'])
tensorflow.keras.layers.Layer(**data)