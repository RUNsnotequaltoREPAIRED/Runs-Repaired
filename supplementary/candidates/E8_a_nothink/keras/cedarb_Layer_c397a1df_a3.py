import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c397a1dfc5297fbd87b7d8b1c3ebff6fab67de22.p', 'rb'))

if 'name' in data and isinstance(data['name'], str):
    data['name'] = re.sub(r'[^a-zA-Z0-9_./-]', '_', data['name'])

tensorflow.keras.layers.Layer(**data)