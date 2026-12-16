import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/7039a8216e02d6ac66e2bbb70c08df7ebd282f4c.p', 'rb'))
if 'theta' in data and data['theta'] is not None:
    theta = data['theta']
    if isinstance(theta, (int, float, np.floating, np.integer)) and theta < 0:
        data['theta'] = abs(float(theta))
    elif isinstance(theta, np.ndarray) and np.any(theta < 0):
        data['theta'] = np.abs(theta)
tensorflow.keras.layers.ThresholdedReLU(**data)