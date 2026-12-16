import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))
if isinstance(data.get('rate'), list):
    data['rate'] = data['rate'][0] if data['rate'] else 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)