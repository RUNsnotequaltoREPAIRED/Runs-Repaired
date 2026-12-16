import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))

if data.get('l1') is not None:
    data['l1'] = abs(float(data['l1']))
if data.get('l2') is not None:
    data['l2'] = abs(float(data['l2']))

tensorflow.keras.layers.ActivityRegularization(**data)