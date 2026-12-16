import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/8cadf19a2433af8d52f5efa743b139b377257dae.p', 'rb'))
# theta removed: original negative value violated the non-negative threshold constraint; layer now uses default theta=1.0
data.pop('theta', None)
tensorflow.keras.layers.ThresholdedReLU(**data)