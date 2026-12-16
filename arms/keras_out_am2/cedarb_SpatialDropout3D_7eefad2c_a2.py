import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))
if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(data['rate'].flat[0])
elif hasattr(data.get('rate'), 'item'):
    data['rate'] = float(data['rate'].item())
tensorflow.keras.layers.SpatialDropout3D(**data)