import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/7039a8216e02d6ac66e2bbb70c08df7ebd282f4c.p', 'rb'))

if 'theta' in data and data['theta'] is not None:
    theta_val = float(data['theta'])
    if np.isnan(theta_val):
        data['theta'] = 1.0
    else:
        data['theta'] = abs(theta_val)

tensorflow.keras.layers.ThresholdedReLU(**data)