import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/8cadf19a2433af8d52f5efa743b139b377257dae.p', 'rb'))
if 'theta' in data:
    theta = data['theta']
    try:
        theta = float(theta)
    except (TypeError, ValueError):
        theta = 0.0
    if not np.isfinite(theta) or theta < 0:
        theta = 0.0
    data['theta'] = theta
tensorflow.keras.layers.ThresholdedReLU(**data)