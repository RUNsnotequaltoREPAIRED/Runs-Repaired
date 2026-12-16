import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

negative_slope = data.get('negative_slope', 0.3)
if negative_slope is None:
    negative_slope = 0.3
elif negative_slope < 0:
    negative_slope = abs(negative_slope)
data['negative_slope'] = float(negative_slope)

tensorflow.keras.layers.LeakyReLU(**data)