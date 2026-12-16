import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/7039a8216e02d6ac66e2bbb70c08df7ebd282f4c.p', 'rb'))
if 'theta' in data and data['theta'] is not None and data['theta'] < 0:
    data['theta'] = abs(data['theta'])
tensorflow.keras.layers.ThresholdedReLU(**data)