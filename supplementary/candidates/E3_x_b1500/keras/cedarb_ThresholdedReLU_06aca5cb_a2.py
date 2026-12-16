import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/06aca5cb179dd8d777bb156bb769cc5a72da6d0d.p', 'rb'))

if 'theta' in data and data['theta'] is not None:
    theta_val = float(data['theta'])
    if theta_val < 0:
        theta_val = abs(theta_val)
    data['theta'] = theta_val

tensorflow.keras.layers.ThresholdedReLU(**data)