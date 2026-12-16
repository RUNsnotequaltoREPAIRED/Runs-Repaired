import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/8577da6e4348321975a02be92cccee7c84e6e9e0.p', 'rb'))

# ReLU expects a float threshold; pick the first element if given a list
if 'threshold' in data and isinstance(data['threshold'], list):
    data['threshold'] = float(data['threshold'][0])

tensorflow.keras.layers.ReLU(**data)