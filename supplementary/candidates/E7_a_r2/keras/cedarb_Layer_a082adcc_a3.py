import pickle
import re
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/a082adccf2f19e3f4ba362404e3bdf7a792bcff9.p', 'rb'))
if isinstance(data.get('name'), str):
    data['name'] = re.sub(r'[^a-zA-Z0-9_\\-]', '_', data['name'])
tensorflow.keras.layers.Layer(**data)