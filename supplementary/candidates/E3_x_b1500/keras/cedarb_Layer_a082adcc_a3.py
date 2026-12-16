import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/a082adccf2f19e3f4ba362404e3bdf7a792bcff9.p', 'rb'))
if isinstance(data, dict):
    name = data.get('name')
    if name is not None:
        name = str(name)
        data['name'] = name.replace('/', '_')
tensorflow.keras.layers.Layer(**data)