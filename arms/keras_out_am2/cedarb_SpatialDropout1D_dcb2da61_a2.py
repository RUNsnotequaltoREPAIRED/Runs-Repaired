import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = float(data[key].flatten()[0])
tensorflow.keras.layers.SpatialDropout1D(**data)