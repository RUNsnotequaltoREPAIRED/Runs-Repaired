import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))
data = {k: v for k, v in data.items() if v is not None}
if 'alpha' in data and data['alpha'] is not None and data['alpha'] >= 0:
    data['negative_slope'] = data.pop('alpha')
for key in ['negative_slope', 'alpha']:
    if key in data and data[key] is not None and data[key] < 0:
        data[key] = 0.0
tensorflow.keras.layers.LeakyReLU(**data)