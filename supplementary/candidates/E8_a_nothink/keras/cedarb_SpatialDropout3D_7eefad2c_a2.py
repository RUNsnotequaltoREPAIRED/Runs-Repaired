import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))
data = {k: (float(np.asarray(v).ravel()[0]) if k == 'rate' else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout3D(**data)