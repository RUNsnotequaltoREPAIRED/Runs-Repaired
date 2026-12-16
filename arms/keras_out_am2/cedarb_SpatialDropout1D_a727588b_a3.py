import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))
if 'Eager' in data:
    del data['Eager']
if 'rate' in data:
    data['rate'] = float(np.clip(data['rate'], 0.0, 1.0))
tensorflow.keras.layers.SpatialDropout1)3D(**data)