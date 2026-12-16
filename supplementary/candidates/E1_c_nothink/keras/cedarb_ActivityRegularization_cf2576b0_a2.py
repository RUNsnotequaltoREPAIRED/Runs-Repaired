import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cf2576b0683094fcb5cda36dc24753166048f3dc.p', 'rb'))
# Removed argument l2: its negative value violated the non-negative float constraint; downstream users must supply l2 >= 0 for activity regularization.
if 'l2' in data:
    del data['l2']
tensorflow.keras.layers.ActivityRegularization(**data)