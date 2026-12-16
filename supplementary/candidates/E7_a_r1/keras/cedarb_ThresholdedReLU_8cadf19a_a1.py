import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/8cadf19a2433af8d52f5efa743b139b377257dae.p', 'rb'))
if 'theta' in data and data['theta'] is not None:
    try:
        theta_val = float(data['theta'])
    except (TypeError, ValueError):
        theta_val = 1.0
    if not np.isfinite(theta_val) or theta_val < 0:
        theta_val = 1.0
    data['theta'] = theta_val
tensorflow.keras.layers.ThresholdedReLU(**data)