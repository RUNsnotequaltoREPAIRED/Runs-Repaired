import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/126dff1d337433cb5bc729c3c7786fa3ebba5643.p', 'rb'))

if isinstance(data, dict):
    try:
        tensorflow.keras.layers.Layer(**data)
    except Exception:
        tensorflow.keras.layers.Layer()
else:
    tensorflow.keras.layers.Layer()