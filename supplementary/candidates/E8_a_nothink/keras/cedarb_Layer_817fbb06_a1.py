import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/817fbb06937116de9f676f39620ebe2c6f878ffe.p', 'rb'))
for key in list(data.keys()):
    val = data[key]
    if isinstance(val, str):
        data[key] = None
tensorflow.keras.layers.Layer(**data)